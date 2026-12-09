
import cv2
import numpy as np
from pathlib import Path

# Configuration
OUTPUT_DIR = Path("data/input")
NUM_IMAGES = 200
IMAGE_WIDTH = 256
IMAGE_HEIGHT = 256
RANDOM_SEED = 42

def generate_dataset():
    """Generate synthetic images for CUDA batch image processing."""

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    # Ensure reproducible results
    np.random.seed(RANDOM_SEED)

    print("Generating synthetic image dataset...")

    for i in range(NUM_IMAGES):

        # Create a blank BGR image
        image = np.zeros(
            (IMAGE_HEIGHT, IMAGE_WIDTH, 3),
            dtype=np.uint8
        )

        # Generate gradient patterns
        for y in range(IMAGE_HEIGHT):
            for x in range(IMAGE_WIDTH):
                image[y, x] = [
                    (x + i * 3) % 256,
                    (y * 2 + i * 5) % 256,
                    (x + y + i * 7) % 256
                ]

        # Add random noise
        noise = np.random.randint(
            0, 25,
            (IMAGE_HEIGHT, IMAGE_WIDTH, 3),
            dtype=np.uint8
        )

        image = cv2.add(image, noise)

        # Add a circle with varying radius
        cv2.circle(
            image,
            (128, 128),
            35 + i % 30,
            (255, 80, 30),
            -1
        )

        # Save image
        filename = OUTPUT_DIR / f"image_{i:03d}.png"
        cv2.imwrite(str(filename), image)

    print(f"Dataset generated successfully!")
    print(f"Number of images: {NUM_IMAGES}")
    print(f"Image dimensions: {IMAGE_WIDTH}x{IMAGE_HEIGHT}")
    print(f"Output directory: {OUTPUT_DIR.resolve()}")


if __name__ == "__main__":
    generate_dataset()
