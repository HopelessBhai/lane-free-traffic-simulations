"""Record five seconds of a fixed-seed mixed-traffic stream."""
from iam import SimParams, run_and_record

if __name__ == "__main__":
    record = run_and_record(SimParams(seed=42), duration=5)
    print(f"{record.n_frames} frames, {record.mask[-1].sum()} active vehicles in the last frame")
