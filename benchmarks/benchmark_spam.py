
import time
import numpy as np

from features.spam import (
    extract_spam_from_file as sealwatch_spam
)

from features.spam_custom import (
    extract_spam_from_file as custom_spam
)


IMAGE_PATH = "data/raw/image_ml_sample/camera.png"
NUM_RUNS = 20


def benchmark(name, extractor):

    # Warm-up
    extractor(IMAGE_PATH)

    times = []

    for _ in range(NUM_RUNS):
        start = time.perf_counter()

        features = extractor(IMAGE_PATH)

        elapsed = time.perf_counter() - start
        times.append(elapsed * 1000)

    mean_time = np.mean(times)
    std_time = np.std(times)

    print(f"\n--- {name} ---")
    print("Number of runs:", NUM_RUNS)
    print("Feature shape:", features.shape)
    print("Feature dtype:", features.dtype)
    print("Feature sum:", features.sum())
    print("Non-zero features:", np.count_nonzero(features))
    print("All finite:", np.all(np.isfinite(features)))
    print(f"Average time (ms): {mean_time:.4f}")
    print(f"Std time (ms): {std_time:.4f}")
    print("Feature storage (bytes):", features.nbytes)

    return mean_time


if __name__ == "__main__":

    print("SPAM-686 PERFORMANCE BENCHMARK")
    print("Image:", IMAGE_PATH)

    custom_time = benchmark(
        "CUSTOM SPAM",
        custom_spam
    )

    sealwatch_time = benchmark(
        "SEALWATCH SPAM",
        sealwatch_spam
    )

    print("\n--- COMPARISON ---")
    print(f"Custom time: {custom_time:.4f} ms")
    print(f"Sealwatch time: {sealwatch_time:.4f} ms")

    print(
        f"Speedup (Custom/Sealwatch): "
        f"{custom_time / sealwatch_time:.2f}x"
    )
