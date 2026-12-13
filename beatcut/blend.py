"""The "AI blend": the frames of a dissolve repainted so that two pictures become one.

In the middle of a dissolve two shots lie on top of each other, and where they do not line up both are
plainly visible. An image diffusion model can repaint such a frame into a single believable picture:
noise is added to the frame part of the way, and the model removes it again, keeping the layout of what it
was given but settling every region on one thing (image-to-image, after SDEdit). The model here is
SD-Turbo, which needs two steps and runs on a laptop.

Painting a dissolve frame by frame does not work: each frame gets its own invented detail and the result
flickers. Three things keep it steady, all standard in video work with image models:

  references   every frame is painted together with two reference pictures and, while it is painted, its
               attention also reads their features. One reference is the middle frame of the dissolve, the
               same for every frame; the other is the frame painted just before, carried along the motion
               to where the new frame is. Painting starts at the middle and works outward.
  keyframes    only one frame in EVERY is painted; the frames between are carried along the motion from
               the painted frames on either side.
  in measure   a frame is repainted in proportion to how doubled it is. Near the ends of a dissolve it is
               almost one shot and is barely touched, so the footage stays the footage; only around the
               middle, where the two shots are mixed half and half, does the model repaint at full strength.

What comes out is softer than footage and is not a record of the trip: where the two shots differ the model
invents what joins them. The method is our own combination; nobody has tested it with viewers.

Needs the packages in requirements-blend.txt and, the first time, a 2.4 GB download of the model.
"""
from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

from .transitions import lab_stats, mix_share, recolored, smoothstep

MODEL = "stabilityai/sd-turbo"
PROMPT = "a landscape photograph, natural light, sharp focus, realistic"
PAINT_SIZE = (640, 360)  # three pictures are painted at once, so this is smaller than the film. At this size the
                         # model holds about 3.6 GB; at 768 x 432 it made a 16 GB laptop with other apps open swap.
FLOW_SIZE = (640, 360)   # motion between frames is measured at this size
MODEL_STEPS = 2          # denoising steps the model runs on each painted frame
STRENGTH = 0.4           # how much of a frame the model may repaint where the two shots are mixed half and half:
                         # more removes more of the double picture and invents more. Tried 0.4 and 0.5 on this
                         # footage; 0.4 flickered less.
WEAKEST = 0.1            # below this strength a frame is left as it is
EVERY = 4                # one frame in this many is painted
EASE = 0.2               # share of a dissolve, at each end, over which the painting fades in or out
SHARPEN = 0.5            # the painting is smaller than the film; this restores some of the lost detail
DETAIL_SIGMA = 1.5


def model_is_here() -> bool:
    """Whether the model has been downloaded already."""
    return any((Path.home() / ".cache" / "huggingface" / "hub").glob("models--stabilityai--sd-turbo/snapshots/*"))


def crisp(picture: np.ndarray, amount: float) -> np.ndarray:
    return cv2.addWeighted(picture, 1 + amount, cv2.GaussianBlur(picture, (0, 0), DETAIL_SIGMA), -amount, 0)


def between(painted_a, painted_b, flow, share, grid):
    """A frame part of the way from one painted frame to the next, each carried along the motion to that moment."""
    from_a = cv2.remap(painted_a, grid[0] - share * flow[..., 0], grid[1] - share * flow[..., 1], cv2.INTER_LINEAR,
                       borderMode=cv2.BORDER_REFLECT_101)
    from_b = cv2.remap(painted_b, grid[0] + (1 - share) * flow[..., 0], grid[1] + (1 - share) * flow[..., 1],
                       cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT_101)
    fade = smoothstep(share)  # longer near each painted frame than halfway, where two sets of detail overlap
    return cv2.addWeighted(from_a, 1 - fade, from_b, fade, 0)


class Painter:
    """SD-Turbo, set up so that every picture of a batch also looks at the first pictures of the batch."""

    def __init__(self):
        try:
            import torch
            import torch.nn.functional as F
            from diffusers import AutoPipelineForImage2Image
        except ImportError as error:
            raise RuntimeError("AI blend needs extra packages: pip install -r requirements-blend.txt") from error
        self.torch = torch
        device = "mps" if torch.backends.mps.is_available() else "cuda" if torch.cuda.is_available() else "cpu"
        half = device != "cpu"
        self.pipe = AutoPipelineForImage2Image.from_pretrained(
            MODEL, torch_dtype=torch.float16 if half else torch.float32, variant="fp16" if half else None).to(device)
        self.pipe.set_progress_bar_config(disable=True)
        painter = self

        class LooksAtReference:
            """Self-attention in which the picture being painted reads the features of the reference pictures too.

            The pictures of a batch are handled one at a time, and only the last one (the picture being
            painted) reads the references; the references read only themselves. Done for the whole batch
            at once, with every picture reading every reference, this step alone needed several gigabytes
            and made a 16 GB laptop swap.
            """

            def __call__(self, attn, hidden_states, encoder_hidden_states=None, attention_mask=None, temb=None,
                         *args, **kwargs):
                residual = hidden_states
                batch = hidden_states.shape[0]
                rows = []
                for b in range(batch):
                    own = hidden_states[b:b + 1]
                    if encoder_hidden_states is not None:
                        source = encoder_hidden_states[b:b + 1]
                        if attn.norm_cross:
                            source = attn.norm_encoder_hidden_states(source)
                    elif b >= painter.references:
                        source = torch.cat([own, hidden_states[:painter.references].reshape(1, -1, own.shape[-1])], dim=1)
                    else:
                        source = own
                    query, key, value = attn.to_q(own), attn.to_k(source), attn.to_v(source)
                    width = key.shape[-1] // attn.heads
                    query, key, value = (x.view(1, -1, attn.heads, width).transpose(1, 2) for x in (query, key, value))
                    out = F.scaled_dot_product_attention(query, key, value)
                    rows.append(out.transpose(1, 2).reshape(1, -1, attn.heads * width).to(own.dtype))
                out = attn.to_out[1](attn.to_out[0](torch.cat(rows, dim=0)))
                if attn.residual_connection:
                    out = out + residual
                return out / attn.rescale_output_factor

        self.references = 1
        looks = LooksAtReference()
        self.pipe.unet.set_attn_processor({name: looks if name.endswith("attn1.processor") else processor
                                           for name, processor in self.pipe.unet.attn_processors.items()})
        self.finder = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM)

    def as_input(self, picture: np.ndarray):
        from PIL import Image

        return Image.fromarray(cv2.cvtColor(cv2.resize(picture, PAINT_SIZE, interpolation=cv2.INTER_AREA),
                                            cv2.COLOR_BGR2RGB))

    def painted_with(self, references: list, picture: np.ndarray, strength: float) -> np.ndarray:
        """The picture painted alongside its references. The noise is the same every time, so nothing depends on chance."""
        steps = max(int(round(MODEL_STEPS / strength)), MODEL_STEPS)
        self.references = len(references)
        count = len(references) + 1
        torch = self.torch
        latents = self.pipe(prompt=[PROMPT] * count, image=references + [self.as_input(picture)],
                            num_inference_steps=steps, strength=(MODEL_STEPS + 0.01) / steps, guidance_scale=0.0,
                            generator=torch.Generator("cpu").manual_seed(1), output_type="latent").images
        # Only the picture being painted is turned back into an image; the references were there to be looked at.
        with torch.no_grad():
            decoded = self.pipe.vae.decode(latents[-1:] / self.pipe.vae.config.scaling_factor).sample[0]
        result = ((decoded.float().clamp(-1, 1) + 1) * 127.5).permute(1, 2, 0).round().to(torch.uint8).cpu().numpy()
        del latents, decoded
        if torch.backends.mps.is_available():
            torch.mps.empty_cache()  # hand memory back between pictures, so the rest of the computer stays usable
        height, width = picture.shape[:2]
        out = cv2.resize(cv2.cvtColor(result, cv2.COLOR_RGB2BGR), (width, height), interpolation=cv2.INTER_CUBIC)
        # The model's pictures are duller than footage, so each takes the colour and contrast of the frame it was painted from.
        return crisp(recolored(out, *lab_stats(picture)), SHARPEN)

    def motion(self, first: np.ndarray, second: np.ndarray) -> np.ndarray:
        """How far each pixel moves from one frame to another, in the frames' own pixels."""
        height, width = first.shape[:2]
        small = [cv2.cvtColor(cv2.resize(f, FLOW_SIZE, interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2GRAY)
                 for f in (first, second)]
        flow = cv2.GaussianBlur(self.finder.calc(small[0], small[1], None), (0, 0), 3)
        flow = cv2.resize(flow, (width, height), interpolation=cv2.INTER_LINEAR)
        flow[..., 0] *= width / FLOW_SIZE[0]
        flow[..., 1] *= height / FLOW_SIZE[1]
        return flow

    def rerendered(self, frames: list[np.ndarray], strength: float = STRENGTH, every: int = EVERY,
                   ease: float = EASE) -> list[np.ndarray]:
        """The frames of one dissolve, painted, and eased into the footage at both ends."""
        count = len(frames)
        if count < 3:
            return frames
        height, width = frames[0].shape[:2]
        keys = sorted(set(range(0, count, every)) | {count - 1})
        grid = np.meshgrid(np.arange(width, dtype=np.float32), np.arange(height, dtype=np.float32))
        middle = int(np.argmin(np.abs(np.array(keys) - count / 2)))
        anchor = self.as_input(frames[keys[middle]])
        # How doubled each frame is: 0 where it shows one shot alone, 1 where the two are mixed half and half.
        share = mix_share((np.arange(count) + 0.5) / count)
        wanted = strength * np.sqrt(2 * np.minimum(share, 1 - share))

        def paint(references, index):
            if wanted[index] < WEAKEST:
                return frames[index]
            return self.painted_with(references, frames[index], float(wanted[index]))
        painted = {keys[middle]: paint([anchor], keys[middle])}
        for step in (1, -1):
            for k in range(middle, len(keys) - 1 if step == 1 else 0, step):
                here, there = keys[k], keys[k + step]
                # The frame painted last, moved to where things are in the frame painted next.
                flow = self.motion(frames[there], frames[here])
                carried = cv2.remap(painted[here], grid[0] + flow[..., 0], grid[1] + flow[..., 1], cv2.INTER_LINEAR,
                                    borderMode=cv2.BORDER_REFLECT_101)
                painted[there] = paint([self.as_input(carried), anchor], there)
        out = []
        for a, b in zip(keys, keys[1:]):
            flow = self.motion(frames[a], frames[b]) if b - a > 1 else None
            for i in range(a, b):
                out.append(painted[a] if i == a else between(painted[a], painted[b], flow, (i - a) / (b - a), grid))
        out.append(painted[keys[-1]])
        lead = max(1, int(round(ease * count)))
        for i in range(count):
            weight = smoothstep(float(np.clip((min(i, count - 1 - i) + 0.5) / lead, 0, 1)))
            out[i] = cv2.addWeighted(frames[i], 1 - weight, out[i], weight, 0)
        return out
