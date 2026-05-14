from pathlib import Path
from typing import Iterable, List, Union

from PIL import Image, ImageDraw, ImageFont


PathLike = Union[str, Path]


def make_contact_sheet(
    image_paths: Iterable[PathLike],
    output_path: PathLike,
    columns: int = 4,
    padding: int = 12,
    add_labels: bool = True,
) -> Path:
    """Create a contact sheet from a list of image paths."""
    paths: List[Path] = [Path(p) for p in image_paths]
    if not paths:
        raise ValueError("No image paths were provided for contact sheet generation.")
    if columns <= 0:
        raise ValueError("columns must be > 0")
    if padding < 0:
        raise ValueError("padding must be >= 0")

    images = [Image.open(path).convert("RGB") for path in paths]
    try:
        max_w = max(image.width for image in images)
        max_h = max(image.height for image in images)

        rows = (len(images) + columns - 1) // columns
        label_h = 18 if add_labels else 0
        tile_h = max_h + label_h

        sheet_w = columns * max_w + (columns + 1) * padding
        sheet_h = rows * tile_h + (rows + 1) * padding
        sheet = Image.new("RGB", (sheet_w, sheet_h), color=(245, 245, 245))
        draw = ImageDraw.Draw(sheet)
        font = ImageFont.load_default()

        for idx, image in enumerate(images):
            row = idx // columns
            col = idx % columns
            left = padding + col * (max_w + padding)
            top = padding + row * (tile_h + padding)

            if add_labels:
                draw.text((left, top), paths[idx].stem, fill=(40, 40, 40), font=font)
            image_top = top + label_h
            sheet.paste(image, (left, image_top))

        output = Path(output_path)
        output.parent.mkdir(parents=True, exist_ok=True)
        sheet.save(output)
        return output
    finally:
        for image in images:
            image.close()

