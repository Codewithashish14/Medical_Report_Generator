import os, argparse
import numpy as np
from PIL import Image, ImageFilter, ImageOps, ImageDraw

def make_xray_like(size=224, disease=False):
    arr = np.linspace(40, 180, size).astype('uint8')
    bg = np.tile(arr, (size,1))
    img = Image.fromarray(bg).convert('L')
    img = img.filter(ImageFilter.GaussianBlur(1.0))
    for _ in range(3):
        x0 = np.random.randint(0, size//4)
        y0 = np.random.randint(size//4, 3*size//4)
        x1 = np.random.randint(3*size//4, size)
        y1 = np.random.randint(size//4, 3*size//4)
        for t in range(100):
            xt = int(x0 + (x1-x0)*t/100 + np.random.randn()*2)
            yt = int(y0 + (y1-y0)*t/100 + np.random.randn()*8)
            if 0<=xt<size and 0<=yt<size:
                img.putpixel((xt, yt), min(255, img.getpixel((xt,yt))+np.random.randint(30,60)))
    if disease:
        rx = np.random.randint(size//6, size//1.5)
        ry = np.random.randint(size//6, size//1.5)
        mask = Image.new('L', (size,size), 0)
        drawm = ImageDraw.Draw(mask)
        drawm.ellipse([size//3, size//3, size//3+rx, size//3+ry], fill=np.random.randint(80,160))
        img = Image.composite(Image.blend(img, Image.new('L',(size,size),200), 0.5), img, mask)
        img = img.filter(ImageFilter.GaussianBlur(3.0))
    img = ImageOps.autocontrast(img)
    return img.convert('RGB')

def generate_folder(out_dir, subset, n_samples, img_size):
    os.makedirs(os.path.join(out_dir, subset, "disease"), exist_ok=True)
    os.makedirs(os.path.join(out_dir, subset, "normal"), exist_ok=True)
    for i in range(n_samples):
        label = "disease" if np.random.rand() < 0.5 else "normal"
        img = make_xray_like(size=img_size, disease=(label=="disease"))
        path = os.path.join(out_dir, subset, label, f"{label}_{i:04d}.png")
        img.save(path)

if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument("--out_dir", type=str, default="data")
    p.add_argument("--train_samples", type=int, default=200)
    p.add_argument("--val_samples", type=int, default=80)
    p.add_argument("--img_size", type=int, default=224)
    args = p.parse_args()
    generate_folder(args.out_dir, "train", args.train_samples, args.img_size)
    generate_folder(args.out_dir, "val", args.val_samples, args.img_size)
    print("Synthetic X-ray dataset created at", args.out_dir)