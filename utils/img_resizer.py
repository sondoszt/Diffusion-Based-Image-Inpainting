from PIL import Image
import sys 

src_img = sys.argv[1]

image = Image.open(src_img)
aspect_ratio = image.width / image.height
u,d,l,r = 0,0,0,0
if aspect_ratio > 1:
    new_height = 512
    new_width = int(512 * aspect_ratio)
    l = r = (new_width - 512) // 2
else:
    new_width = 512
    new_height = int(512 / aspect_ratio)
    u = d = (new_height - 512) // 2
image = image.resize((new_width, new_height))
image = image.crop((l, u, 512 + l, 512 + u))
new_name = src_img.split(".")[0] + "_512" + "." + src_img.split(".")[1]
image.save(new_name)