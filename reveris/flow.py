"""Wan flow matching, hierarchical guidance and four-step DMD2 sampling."""

from __future__ import annotations

from dataclasses import dataclass

import torch

from .encoding import masked


@dataclass
class Conditions:
    source: torch.Tensor
    image: torch.Tensor
    text: torch.Tensor
    ref_video: torch.Tensor
    ref_image: torch.Tensor
    ref_text: torch.Tensor
    null_video: torch.Tensor | None = None
    null_image: torch.Tensor | None = None
    empty_text: torch.Tensor | None = None

    @classmethod
    def from_cache(cls, target, reference, null):
        return cls(
            masked(target["first"]),
            target["image"],
            target["text"],
            torch.cat((reference["clean"], masked(reference["first"])), dim=1),
            reference["image"],
            reference["text"],
            torch.cat((null["clean"], masked(null["clean"])), dim=1),
            null["image"],
            null["text"],
        )

    def velocity(self, model, sample, sigma, state=3):
        """c0 = image, c1 adds target text, c2 adds reference text, c3 adds video."""
        if state not in (0, 1, 2, 3) or (state != 3 and self.null_video is None):
            raise ValueError("Classifier-free guidance requires encoded null conditions")
        return model(
            hidden_states=torch.cat((sample.to(self.source.dtype), self.source), dim=1),
            timestep=(sigma.float() * 1000).expand(len(sample)),
            encoder_hidden_states=self.text if state >= 1 else self.empty_text,
            encoder_hidden_states_image=self.image,
            ref_hidden_states=self.ref_video if state == 3 else self.null_video,
            ref_encoder_hidden_states=self.ref_text if state >= 2 else self.empty_text,
            ref_encoder_hidden_states_image=self.ref_image if state == 3 else self.null_image,
        )

    @torch.no_grad()
    def guided_teacher(self, model, sample, sigma):
        v0, v1, v2, v3 = [self.velocity(model, sample, sigma, i) for i in range(4)]
        return v0 + 4 * (v1 - v0) + 5 * (v2 - v1) + 2 * (v3 - v2)


def training_sigmas(device):
    levels = torch.arange(1000, 0, -1, dtype=torch.float64) / 1000
    return (3 * levels / (1 + 2 * levels)).to(device=device, dtype=torch.float32)


def student_sigmas(device="cpu"):
    # Use phase boundaries of the dense 50-step teacher, including terminal zero.
    dense = training_sigmas(device)[::20]
    return torch.cat((dense[[0, 12, 25, 37]], dense.new_zeros(1)))


def flow_clean(sample, velocity, sigma):
    return sample.float() - sigma.float() * velocity.float()


def flow_renoise(clean, noise, sigma):
    return (1 - sigma) * clean.float() + sigma * noise.float()


def noise_like(sample, generator):
    return torch.randn(sample.shape, device=sample.device, dtype=sample.dtype, generator=generator)


@torch.no_grad()
def sample_student(model, conditions, generator):
    """Only full conditioning, one DiT evaluation per step."""
    shape = conditions.source[:, 4:]
    sigmas = student_sigmas(shape.device)
    sample = noise_like(shape.float(), generator)
    for i, sigma in enumerate(sigmas[:-1]):
        velocity = conditions.velocity(model, sample, sigma)
        clean = flow_clean(sample, velocity, sigma)
        if i < 3:
            sample = flow_renoise(clean, noise_like(sample, generator), sigmas[i + 1])
    return clean


def dropout_state(u):
    q_target, q_text, q_visual = 0.10, 0.167, 0.267
    p1 = (1 - q_target) * q_text
    p2 = (1 - q_target) * (1 - q_text) * q_visual
    if u < q_target:
        return 0
    if u < q_target + p1:
        return 1
    if u < q_target + p1 + p2:
        return 2
    return 3


def teacher_loss(model, clean, conditions, levels, state, generator):
    noise = noise_like(clean, generator)
    u = torch.randn((), device=clean.device, generator=generator).sigmoid()
    sigma = levels[(u * len(levels)).long().clamp(max=len(levels) - 1)]
    t = sigma.to(clean.dtype)
    noisy = (1 - t) * clean + t * noise
    velocity = conditions.velocity(model, noisy, sigma, state)
    return (velocity.float() - (noise - clean).float()).square().mean()


def simulated_clean(student, conditions, sigmas, index, generator):
    """Back-simulate a randomly chosen step. Only its final prediction needs gradients."""
    with torch.no_grad():
        # Reserve independent noise for the selected step, separate from
        # all noise drawn along the simulated trajectory.
        noise = noise_like(conditions.source[:, 4:].float(), generator)
        sample = noise_like(noise, generator)
        for i in range(index):
            velocity = conditions.velocity(student, sample, sigmas[i])
            clean = flow_clean(sample, velocity, sigmas[i])
            sample = flow_renoise(clean, noise_like(noise, generator), sigmas[i + 1])
        sample = flow_renoise(clean, noise, sigmas[index]) if index else noise
    return flow_clean(sample, conditions.velocity(student, sample, sigmas[index]), sigmas[index])


def distribution_loss(teacher, fake, generated, conditions, levels, generator):
    # Normalize the DMD direction per sample. Do not differentiate either score.
    with torch.no_grad():
        i = torch.randint(20, 980, (), device=generated.device, generator=generator)
        sigma = levels[i]
        noisy = flow_renoise(generated, noise_like(generated, generator), sigma)
        real_clean = flow_clean(noisy, conditions.guided_teacher(teacher, noisy, sigma), sigma)
        fake_clean = flow_clean(noisy, conditions.velocity(fake, noisy, sigma), sigma)
        normalizer = (generated - real_clean).abs().mean(dim=(1, 2, 3, 4), keepdim=True)
        direction = torch.nan_to_num((fake_clean - real_clean) / normalizer)
        target = (generated - direction).detach()
    return 0.5 * (generated - target).square().mean()


def fake_loss(fake, generated, conditions, levels, generator):
    clean = generated.detach()
    sigma = levels[torch.randint(len(levels), (), device=clean.device, generator=generator)]
    noise = noise_like(clean, generator)
    noisy = flow_renoise(clean, noise, sigma)
    velocity = conditions.velocity(fake, noisy, sigma)
    return (velocity.float() - (noise - clean)).square().mean()
