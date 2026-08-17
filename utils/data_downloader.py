import os
import random
import logging
from PIL import Image, ImageDraw, ImageFont

# Set up logging
logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
logger = logging.getLogger(__name__)

# List of typical LaTeX equations for mock training
MOCK_EQUATIONS = [
    "a + b = c",
    "x ^ 2 + y ^ 2 = z ^ 2",
    "\\frac{ a }{ b } = c",
    "\\sum_{ i = 1 }^n i",
    "\\alpha + \\beta = 1",
    "f ( x ) = \\sin ( x )",
    "E = m c ^ 2",
    "a \\cdot x + b = 0",
    "\\sqrt{ x } = y",
    "1 + 2 = 3",
    "y = m x + c",
    "A = \\pi r ^ 2",
    "\\theta + \\phi = \\pi",
    "\\cos ^ 2 ( x ) + \\sin ^ 2 ( x ) = 1",
    "\\lim_{ x \\to 0 } x = 0",
    "\\int_0^1 x d x = \\frac{ 1 }{ 2 }",
    "a_n = a_1 + ( n - 1 ) d",
    "a ^ 2 - b ^ 2 = ( a - b ) ( a + b )",
    "x = \\frac{ - b \\pm \\sqrt{ b ^ 2 - 4 a c } }{ 2 a }",
    "e ^ { i \\pi } + 1 = 0"
]

def generate_dummy_image(text, output_path, img_size=(256, 64)):
    """
    Generates a grayscale image with the equation text rendered on a white background,
    simulating handwritten text with some added noise/variability.
    """
    width, height = img_size
    # Grayscale image (L mode), initialized to white (255)
    img = Image.new("L", (width, height), color=255)
    draw = ImageDraw.Draw(img)
    
    # Try to load a standard Windows font, fallback to default if not found
    font = None
    font_paths = [
        "arial.ttf",
        "C:\\Windows\\Fonts\\arial.ttf",
        "calibri.ttf",
        "C:\\Windows\\Fonts\\calibri.ttf"
    ]
    for fp in font_paths:
        try:
            # Load font with some size variability
            font_size = random.randint(18, 22)
            font = ImageFont.truetype(fp, font_size)
            break
        except OSError:
            continue
            
    if font is None:
        font = ImageFont.load_default()
        
    # Get text dimensions to center it
    try:
        # Pillow >= 10.0.0
        text_w = draw.textlength(text, font=font)
        # Approximate height
        text_h = 20
    except AttributeError:
        # Fallback
        text_w = len(text) * 8
        text_h = 15

    # Center coordinates with slight random jitter to simulate handwriting placement
    x = max(10, int((width - text_w) / 2) + random.randint(-8, 8))
    y = max(10, int((height - text_h) / 2) + random.randint(-4, 4))
    
    # Draw equation in black (0)
    draw.text((x, y), text, fill=0, font=font)
    
    # Add simple background noise (strokes/lines mimicking stray strokes)
    for _ in range(random.randint(1, 3)):
        x1 = random.randint(0, width)
        y1 = random.randint(0, height)
        x2 = x1 + random.randint(-20, 20)
        y2 = y1 + random.randint(-5, 5)
        # Semi-gray stray lines
        draw.line([(x1, y1), (x2, y2)], fill=random.randint(180, 230), width=1)
        
    img.save(output_path)

def scaffold_dummy_dataset(base_dir="data", num_train=100, num_val=20):
    """
    Scaffolds the target directories and generates synthetic datasets if raw directories do not exist.
    """
    raw_dir = os.path.join(base_dir, "raw")
    train_img_dir = os.path.join(raw_dir, "train_images")
    val_img_dir = os.path.join(raw_dir, "val_images")
    
    os.makedirs(train_img_dir, exist_ok=True)
    os.makedirs(val_img_dir, exist_ok=True)
    
    train_label_path = os.path.join(raw_dir, "train_labels.txt")
    val_label_path = os.path.join(raw_dir, "val_labels.txt")
    
    # Generate Training dataset
    logger.info(f"Generating {num_train} dummy training samples...")
    with open(train_label_path, "w", encoding="utf-8") as f:
        for i in range(num_train):
            filename = f"train_{i:04d}.png"
            formula = random.choice(MOCK_EQUATIONS)
            img_path = os.path.join(train_img_dir, filename)
            generate_dummy_image(formula, img_path)
            f.write(f"{filename}\t{formula}\n")
            
    # Generate Validation dataset
    logger.info(f"Generating {num_val} dummy validation samples...")
    with open(val_label_path, "w", encoding="utf-8") as f:
        for i in range(num_val):
            filename = f"val_{i:04d}.png"
            formula = random.choice(MOCK_EQUATIONS)
            img_path = os.path.join(val_img_dir, filename)
            generate_dummy_image(formula, img_path)
            f.write(f"{filename}\t{formula}\n")
            
    logger.info("Dummy CROHME dataset scaffolding completed successfully.")

if __name__ == "__main__":
    scaffold_dummy_dataset(num_train=400, num_val=80)
