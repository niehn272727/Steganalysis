import wave
import os
import math
import struct

os.makedirs("data/audio/cover", exist_ok=True)
os.makedirs("data/audio/stego", exist_ok=True)

sample_rate = 16000
duration = 1
frequency = 440

for label in ["cover", "stego"]:
    for i in range(5):
        path = f"data/audio/{label}/{label}_{i}.wav"

        with wave.open(path, "w") as wav:
            wav.setnchannels(1)
            wav.setsampwidth(2)
            wav.setframerate(sample_rate)

            for n in range(sample_rate * duration):
                value = int(
                    10000 * math.sin(
                        2 * math.pi * frequency * n / sample_rate
                    )
                )
                wav.writeframes(struct.pack("<h", value))

print("Da tao audio mau.")
