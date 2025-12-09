import cv2
import numpy as np
import gradio as gr

# =========================
# 1. ENHANCEMENT
# =========================

def enhance_image(img, denoise_strength, sharpen_strength, contrast_clip, superres_scale):
    """
    img: RGB (numpy array) từ Gradio
    """

    img_bgr = cv2.cvtColor(img, cv2.COLOR_RGB2BGR)

    # ----- Lọc nhiễu (có model) -----
    if denoise_strength > 0:
        img_bgr = cv2.fastNlMeansDenoisingColored(
            img_bgr, None,
            denoise_strength, denoise_strength,
            7, 21
        )

    # ----- Sharpen (cái này t nghĩ phần super resolution cũng giải quyết được) -----
    if sharpen_strength > 0:
        k = 5 + sharpen_strength  # tăng độ “gắt”
        kernel = np.array([[0, -1, 0],
                           [-1, k, -1],
                           [0, -1, 0]], dtype=np.float32)
        img_bgr = cv2.filter2D(img_bgr, -1, kernel)

    # ----- Tăng tương phản với CLAHE (k có model tăng tương phản đầu cái này thuần xử lý) -----
    lab = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2LAB)
    l, a, b = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=contrast_clip, tileGridSize=(8, 8))
    cl = clahe.apply(l)
    limg = cv2.merge((cl, a, b))
    img_bgr = cv2.cvtColor(limg, cv2.COLOR_LAB2BGR)

    # ----- Super-resolution đơn giản (cái này lên github nhiều model) -----
    if superres_scale > 1.0:
        h, w = img_bgr.shape[:2]
        img_bgr = cv2.resize(
            img_bgr,
            (int(w * superres_scale), int(h * superres_scale)),
            interpolation=cv2.INTER_CUBIC
        )

    img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
    return img_rgb


# =========================
# 2. AUTO EDIT (mấy cái này con chat gợi ý nên t k rõ nhé=)))
# =========================

def auto_edit(img, auto_rotate, auto_crop):
    img_bgr = cv2.cvtColor(img, cv2.COLOR_RGB2BGR)

    # ----- Tự xoay rất đơn giản -----
    # Ý tưởng demo: nếu ảnh khá "dọc" thì xoay 90 cho thành ngang
    if auto_rotate:
        h, w = img_bgr.shape[:2]
        if h > w:  # “đoán” là ảnh đang đứng
            img_bgr = cv2.rotate(img_bgr, cv2.ROTATE_90_CLOCKWISE)

    # ----- Tự crop theo contour lớn nhất -----
    if auto_crop:
        gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
        # Dùng Otsu để tách foreground/background
        _, th = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

        contours, _ = cv2.findContours(th, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if len(contours) > 0:
            c = max(contours, key=cv2.contourArea)
            x, y, w, h = cv2.boundingRect(c)
            img_bgr = img_bgr[y:y+h, x:x+w]

    return cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)


# =========================
# 3. SEGMENTATION (có thể test thử yolo 11 hoặc mấy pretrained model huggingface)
# =========================

def segment_image(img, method, thresh_val, block_size, C):
    gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)

    if method == "Global threshold":
        _, mask = cv2.threshold(gray, thresh_val, 255, cv2.THRESH_BINARY)
    else:
        # block_size phải lẻ và >= 3
        if block_size % 2 == 0:
            block_size += 1
        if block_size < 3:
            block_size = 3

        mask = cv2.adaptiveThreshold(
            gray, 255,
            cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
            cv2.THRESH_BINARY,
            block_size, C
        )

    # Áp mask lên ảnh gốc
    result = cv2.bitwise_and(img, img, mask=mask)
    return mask, result


# =========================
# 4. GRADIO UI
# =========================

with gr.Blocks(title="Image Processing Demo") as demo:
    gr.Markdown("## Topic 7 – Xử lý ảnh (demo app)")

    with gr.Tab("1. Enhancement"):
        with gr.Row():
            in_img_1 = gr.Image(type="numpy", label="Input image")
            out_img_1 = gr.Image(type="numpy", label="Enhanced image")

        with gr.Row():
            denoise_strength = gr.Slider(0, 20, value=10, step=1, label="Denoise strength")
            sharpen_strength = gr.Slider(0, 5, value=1, step=1, label="Sharpen strength")
        with gr.Row():
            contrast_clip = gr.Slider(1.0, 5.0, value=2.0, step=0.1, label="Contrast (CLAHE clip limit)")
            superres_scale = gr.Slider(1.0, 4.0, value=1.0, step=0.5, label="Super-resolution scale")

        btn_enhance = gr.Button("Run enhancement")

        btn_enhance.click(
            enhance_image,
            inputs=[in_img_1, denoise_strength, sharpen_strength, contrast_clip, superres_scale],
            outputs=out_img_1
        )

    with gr.Tab("2. Auto Edit"):
        with gr.Row():
            in_img_2 = gr.Image(type="numpy", label="Input image")
            out_img_2 = gr.Image(type="numpy", label="Edited image")

        auto_rotate = gr.Checkbox(True, label="Auto rotate")
        auto_crop = gr.Checkbox(True, label="Auto crop")

        btn_edit = gr.Button("Run auto edit")

        btn_edit.click(
            auto_edit,
            inputs=[in_img_2, auto_rotate, auto_crop],
            outputs=out_img_2
        )

    with gr.Tab("3. Segmentation"):
        with gr.Row():
            in_img_3 = gr.Image(type="numpy", label="Input image")
            out_mask = gr.Image(type="numpy", label="Mask (binary)")
            out_seg = gr.Image(type="numpy", label="Segmented image")

        method = gr.Radio(["Global threshold", "Adaptive threshold"], value="Global threshold", label="Method")
        thresh_val = gr.Slider(0, 255, value=128, step=1, label="Global threshold value")
        block_size = gr.Slider(3, 51, value=21, step=2, label="Block size (adaptive)")
        C = gr.Slider(-20, 20, value=5, step=1, label="C (adaptive)")

        def update_visibility(m):
            # Cho đẹp: khi dùng Global thì ẩn block_size, C trong UI (chỉ là cosmetic, không bắt buộc)
            show_global = m == "Global threshold"
            return {
                thresh_val: gr.update(visible=show_global),
                block_size: gr.update(visible=not show_global),
                C: gr.update(visible=not show_global),
            }

        method.change(update_visibility, inputs=method, outputs=[thresh_val, block_size, C])

        btn_seg = gr.Button("Run segmentation")

        btn_seg.click(
            segment_image,
            inputs=[in_img_3, method, thresh_val, block_size, C],
            outputs=[out_mask, out_seg]
        )

# Chạy app
if __name__ == "__main__":
    demo.launch()
