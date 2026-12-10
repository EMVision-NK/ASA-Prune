import av
import numpy as np


def sample_video_pyav(video_path, num_frames):
    """Return uniformly sampled RGB frames, source indices, frame count and FPS."""
    if num_frames < 1:
        raise ValueError("num_frames must be positive")
    with av.open(video_path) as container:
        stream = container.streams.video[0]
        total = stream.frames
        fps = float(stream.average_rate or 1.0)
        # Container metadata can omit or misreport the number of frames.
        indices = np.linspace(0, total - 1, num_frames, dtype=int).tolist() if total else []
        wanted = set(indices)
        decoded = 0
        frames = {}
        for frame in container.decode(stream):
            if decoded in wanted:
                frames[decoded] = frame.to_ndarray(format="rgb24")
            decoded += 1
    if decoded == 0:
        return None
    if total != decoded:
        indices = np.linspace(0, decoded - 1, num_frames, dtype=int).tolist()
        wanted = set(indices)
        with av.open(video_path) as container:
            frames = {i: f.to_ndarray(format="rgb24") for i, f in enumerate(container.decode(video=0)) if i in wanted}
    return np.stack([frames[i] for i in indices]), indices, decoded, fps


def read_video_pyav(video_path, num_frm=64):
    sampled = sample_video_pyav(video_path, num_frm)
    if sampled is None:
        raise ValueError(f"No video frames in {video_path}")
    return sampled[0]
