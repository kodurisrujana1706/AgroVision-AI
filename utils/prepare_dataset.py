import os
import shutil
import random
from pathlib import Path

# ==========================================
# AGROVISION-AI DATASET PREPARATION
# ==========================================

# Original PlantVillage dataset location
SOURCE = Path(
    r"C:\Users\vinit\OneDrive\Desktop\PlantVillage\PlantVillage"
)

# Destination inside AgroVision-AI
PROJECT_ROOT = Path(__file__).resolve().parent.parent
DESTINATION = PROJECT_ROOT / "dataset"

# Dataset splitting percentages
TRAIN_RATIO = 0.70
VAL_RATIO = 0.15
TEST_RATIO = 0.15

# Fixed random seed for reproducibility
SEED = 42

# Rebuild destination folders to remove stale images
REBUILD_DATASET = True

# Supported image formats
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png"}


def prepare_dataset():

    print("\n================================")
    print(" AGROVISION-AI DATASET PREPARATION")
    print("================================\n")

    # Check source folder
    if not SOURCE.exists():
        print("ERROR: PlantVillage dataset not found!")
        print("Check your source folder path:")
        print(SOURCE)
        return

    # Check split percentages
    if abs(TRAIN_RATIO + VAL_RATIO + TEST_RATIO - 1) > 1e-9:
        print("ERROR: Dataset ratios must total 100%.")
        return

    # Find disease categories
    categories = sorted([
        folder for folder in SOURCE.iterdir()
        if folder.is_dir()
    ])

    if not categories:
        print("ERROR: No disease category folders found!")
        return

    # Rebuild destination folders
    splits = ["train", "validation", "test"]

    for split in splits:

        split_folder = DESTINATION / split

        if REBUILD_DATASET and split_folder.exists():
            shutil.rmtree(split_folder)

        split_folder.mkdir(
            parents=True,
            exist_ok=True
        )

    print("Source:", SOURCE)
    print("Destination:", DESTINATION)

    rng = random.Random(SEED)

    total_images = 0
    total_copied = 0
    total_skipped = 0

    # Process each category
    for category in categories:

        images = sorted([
            image for image in category.iterdir()
            if image.is_file()
            and image.suffix.lower() in IMAGE_EXTENSIONS
        ])

        if len(images) < 3:
            print(f"\nSkipping {category.name}: too few images")
            continue

        # Shuffle images
        rng.shuffle(images)

        total = len(images)

        # Calculate split sizes
        train_end = int(total * TRAIN_RATIO)
        val_end = train_end + int(total * VAL_RATIO)

        dataset_splits = {
            "train": images[:train_end],
            "validation": images[train_end:val_end],
            "test": images[val_end:]
        }

        print(f"\nCategory: {category.name}")
        print(f"Total images: {total}")

        # Copy images into destination folders
        for split_name, split_images in dataset_splits.items():

            target_folder = (
                DESTINATION / split_name / category.name
            )

            target_folder.mkdir(
                parents=True,
                exist_ok=True
            )

            copied = 0
            skipped = 0

            for image in split_images:

                destination_file = target_folder / image.name

                if destination_file.exists():
                    skipped += 1
                    continue

                try:
                    shutil.copy2(
                        image,
                        destination_file
                    )

                    copied += 1

                except OSError as error:

                    print(
                        f"ERROR copying {image.name}: {error}"
                    )

            print(
                f"{split_name}: "
                f"{len(split_images)} expected | "
                f"{copied} copied | "
                f"{skipped} already present"
            )

            total_copied += copied
            total_skipped += skipped

        total_images += total

    # Final report
    print("\n================================")
    print(" DATASET PREPARATION COMPLETED")
    print("================================")

    print("Total source images:", total_images)
    print("New images copied:", total_copied)
    print("Already present:", total_skipped)

    print("Destination:", DESTINATION)

    print("\nDataset folders:")

    final_total = 0

    for split in splits:

        split_folder = DESTINATION / split

        category_count = sum(
            1 for folder in split_folder.iterdir()
            if folder.is_dir()
        )

        image_count = sum(
            1 for image in split_folder.rglob("*")
            if image.is_file()
            and image.suffix.lower() in IMAGE_EXTENSIONS
        )

        final_total += image_count

        print(
            f"{split}: {category_count} categories, "
            f"{image_count} images"
        )

    print("\nTotal destination images:", final_total)

    print("\nAgroVision-AI dataset is ready!")


if __name__ == "__main__":
    prepare_dataset()
