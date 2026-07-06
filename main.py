import time

from PIL import Image

from realesrgan_ncnn_py import Realesrgan

INPUT_PATH = "image.jpg"
OUTPUT_PATH = "image_upscaled.png"

# Chọn model:
#   0 = realesr-animevideov3-x2  (x2)
#   1 = realesr-animevideov3-x3  (x3)
#   2 = realesr-animevideov3-x4  (x4)
#   3 = realesrgan-x4plus-anime  (x4)
#   4 = realesrgan-x4plus        (x4, ảnh thật)
MODEL = 3
GPUID = 0          # -1 = CPU, 0 = GPU Vulkan đầu tiên
TTA_MODE = False   # True = 8-hướng augmentation (chậm hơn, chất lượng hơn)
TILESIZE = 0       # 0 = tự chọn theo VRAM, hoặc số >= 32


def main() -> None:
    with Image.open(INPUT_PATH) as image:
        print(f"Input : {INPUT_PATH}  size={image.size}  mode={image.mode}")

        engine = Realesrgan(
            gpuid=GPUID,
            tta_mode=TTA_MODE,
            tilesize=TILESIZE,
            model=MODEL,
        )

        t0 = time.perf_counter()
        out = engine.process_pil(image)
        elapsed = time.perf_counter() - t0

        print(f"Output: {OUTPUT_PATH}  size={out.size}  mode={out.mode}  ({elapsed:.2f}s)")
        out.save(OUTPUT_PATH)


if __name__ == "__main__":
    main()