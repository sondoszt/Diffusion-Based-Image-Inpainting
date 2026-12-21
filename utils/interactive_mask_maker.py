#chatgpt generated program to create interactive mask maker for image segmentation task
# with some human intervention, because nothing works out of the box hehe
import numpy as np
import matplotlib.pyplot as plt
import sys
from PIL import Image


# =========================
# Config
# =========================
BRUSH_RADIUS = 8  # pixels
MASK_VALUE_DRAW = 0
MASK_VALUE_ERASE = 1
MIN_BRUSH = 1
MAX_BRUSH = 100

# =========================
# Load image
# =========================
img_path = sys.argv[1]
img = Image.open(img_path).convert("RGB")
img_np = np.array(img)

H, W, _ = img_np.shape
mask = np.ones((H, W), dtype=np.uint8)

# =========================
# Helpers
# =========================
def draw_circle(mask, cx, cy, r, value):
    y, x = np.ogrid[-cy:H-cy, -cx:W-cx]
    circle = x*x + y*y <= r*r
    mask[circle] = value

def update_display():
    overlay = img_np.copy()
    overlay[mask == 0] = [255, 0, 0]
    im.set_data(overlay)
    ax.set_title(f"Brush radius: {BRUSH_RADIUS}")
    fig.canvas.draw_idle()

# =========================
# Mouse
# =========================
is_drawing = False
current_value = 0

def on_press(event):
    global is_drawing, current_value
    if event.inaxes is None:
        return

    is_drawing = True
    # Left click = mask (set to 0)
    if event.button == 1:
        current_value = 0
    # Right click = restore (set to 1)
    elif event.button == 3:
        current_value = 1
    on_move(event)

def on_release(event):
    global is_drawing
    is_drawing = False

def on_move(event):
    if not is_drawing or event.inaxes is None:
        return

    x, y = int(event.xdata), int(event.ydata)
    draw_circle(mask, x, y, BRUSH_RADIUS, current_value)
    update_display()

# =========================
# Keyboard
# =========================
def on_key(event):
    global BRUSH_RADIUS, mask

    if event.key == '[':
        BRUSH_RADIUS = max(MIN_BRUSH, BRUSH_RADIUS - 1)
    elif event.key == ']':
        BRUSH_RADIUS = min(MAX_BRUSH, BRUSH_RADIUS + 1)
    elif event.key == 'r':
        mask[:] = 1
    elif event.key == 'q':
        plt.close(fig)
        return

    update_display()

# =========================
# Display
# =========================
fig, ax = plt.subplots()
im = ax.imshow(img_np)
ax.axis("off")

fig.canvas.mpl_connect("button_press_event", on_press)
fig.canvas.mpl_connect("button_release_event", on_release)
fig.canvas.mpl_connect("motion_notify_event", on_move)
fig.canvas.mpl_connect("key_press_event", on_key)

update_display()
plt.show()


# =========================
# Save mask
# =========================

#mask_name = "masks/" + img_path.split("/")[-1].split(".")[0] + "_mask"
import os

# get only the filename without folders
base = os.path.basename(img_path)           # nature_512.jpeg
name = os.path.splitext(base)[0]            # nature_512

mask_name = os.path.join("masks", name + "_mask")
# Save as PNG (0 or 255)
mask_png = (mask * 255).astype(np.uint8)
Image.fromarray(mask_png).save(mask_name + ".png")

# Save as NumPy array (0 or 1)
np.save(mask_name+".npy", mask)

print("Saved: "+mask_name+".png and "+mask_name+".npy")