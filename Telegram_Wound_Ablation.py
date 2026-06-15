"Telegram-Based Wound Segmentation Bot for Ablation-Test Comparison"
"================================================================="

import os
import csv
import time
import uuid
import html
import shutil
import logging
import warnings
from collections import OrderedDict

import numpy as np
import tensorflow as tf
from PIL import Image, ImageDraw, ImageFont
from scipy.ndimage import sobel

from telegram import Update
from telegram.ext import (
    ApplicationBuilder,
    CommandHandler,
    MessageHandler,
    ContextTypes,
    filters,
)

from tensorflow.keras import layers
from tensorflow.keras.models import load_model
from tensorflow.keras.layers import (
    Layer,
    Conv2D,
    Conv2DTranspose,
    MaxPooling2D,
    GlobalAveragePooling2D,
    Dense,
    BatchNormalization,
    Activation,
    Dropout,
    Multiply,
    concatenate,
)
from tensorflow.keras.regularizers import l2


# ============================================================
# CONFIG
# ============================================================

BOT_TOKEN = "8762987006:AAEU4yki4IWRJziVeziCVGuGMA7TfXFoYRo"

IMG_SIZE = 224
DEFAULT_THRESHOLD = 0.50
TEMP_DIR = "telegram_temp_ablation"
os.makedirs(TEMP_DIR, exist_ok=True)

ABLATION_MODEL_PATHS = OrderedDict({
    # "A0_fibo_multiscale_no_attention": r"Best_model_wound2_fibonacci_ablation/A2_fibo_dilation/best_model.keras",
    # "A1_fibo_attention_no_golden_skip": r"Best_model_wound2_fibonacci_ablation/A3_fibo_attention/best_model.keras",
    # "A2_fibo_golden_skip_no_boundary": r"Best_model_wound2_fibonacci_ablation/A4_fibo_golden_skip/best_model.keras",
    "A3_full_fibowound": r"Best_model_wound2_fibonacci_ablation/A5_full_fibowound/best_model.keras",

})

MAX_MODELS_TO_SEND_IN_SINGLE_BATCH = 10

warnings.filterwarnings("ignore")
tf.get_logger().setLevel(logging.ERROR)
logging.basicConfig(
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
    level=logging.INFO,
)


# ============================================================
# METRICS AND LOSSES USED WHEN SAVING / LOADING MODELS
# ============================================================

def dice_coefficient(y_true, y_pred, smooth=1e-6):
    y_true = tf.cast(y_true, tf.float32)
    y_pred = tf.cast(y_pred, tf.float32)
    intersection = tf.reduce_sum(y_true * y_pred)
    denominator = tf.reduce_sum(y_true) + tf.reduce_sum(y_pred)
    return (2.0 * intersection + smooth) / (denominator + smooth)


def jaccard_index(y_true, y_pred, smooth=1e-6):
    y_true = tf.cast(y_true, tf.float32)
    y_pred = tf.cast(y_pred, tf.float32)
    intersection = tf.reduce_sum(y_true * y_pred)
    union = tf.reduce_sum(y_true) + tf.reduce_sum(y_pred) - intersection
    return (intersection + smooth) / (union + smooth)


def precision_metric(y_true, y_pred, smooth=1e-6):
    y_true = tf.cast(y_true, tf.float32)
    y_pred = tf.cast(y_pred, tf.float32)
    tp = tf.reduce_sum(y_true * y_pred)
    pp = tf.reduce_sum(y_pred)
    return tp / (pp + smooth)


def recall_metric(y_true, y_pred, smooth=1e-6):
    y_true = tf.cast(y_true, tf.float32)
    y_pred = tf.cast(y_pred, tf.float32)
    tp = tf.reduce_sum(y_true * y_pred)
    ap = tf.reduce_sum(y_true)
    return tp / (ap + smooth)


def tversky_loss(y_true, y_pred, alpha=0.7, beta=0.3, smooth=1e-6):
    y_true = tf.cast(y_true, tf.float32)
    y_pred = tf.clip_by_value(tf.cast(y_pred, tf.float32), smooth, 1.0 - smooth)
    tp = tf.reduce_sum(y_true * y_pred)
    fp = tf.reduce_sum((1.0 - y_true) * y_pred)
    fn = tf.reduce_sum(y_true * (1.0 - y_pred))
    tversky = (tp + smooth) / (tp + alpha * fp + beta * fn + smooth)
    return 1.0 - tversky


def dice_loss(y_true, y_pred, smooth=1e-6):
    return 1.0 - dice_coefficient(y_true, y_pred, smooth=smooth)


def fibo_boundary_loss(y_true, y_pred, fib_scales=(1, 2, 3, 5), smooth=1e-6):
    y_true = tf.cast(y_true, tf.float32)
    y_pred = tf.cast(y_pred, tf.float32)
    h = tf.shape(y_pred)[1]
    w = tf.shape(y_pred)[2]
    total_loss = 0.0
    total_weight = 0.0

    for scale in fib_scales:
        if scale > 1:
            new_h = tf.maximum(1, h // scale)
            new_w = tf.maximum(1, w // scale)
            pred_s = tf.image.resize(y_pred, size=(new_h, new_w), method="bilinear")
            true_s = tf.image.resize(y_true, size=(new_h, new_w), method="nearest")
        else:
            pred_s = y_pred
            true_s = y_true

        pred_edge = tf.image.sobel_edges(pred_s)
        true_edge = tf.image.sobel_edges(true_s)
        pred_edge = tf.sqrt(tf.reduce_sum(tf.square(pred_edge), axis=-1) + smooth)
        true_edge = tf.sqrt(tf.reduce_sum(tf.square(true_edge), axis=-1) + smooth)

        weight = 1.0 / float(scale)
        total_loss += weight * tf.reduce_mean(tf.abs(pred_edge - true_edge))
        total_weight += weight

    return total_loss / total_weight


def fibo_wound_loss(y_true, y_pred):
    bce = tf.keras.losses.binary_crossentropy(y_true, y_pred)
    bce = tf.reduce_mean(bce)
    tv = tversky_loss(y_true, y_pred, alpha=0.7, beta=0.3)
    dl = dice_loss(y_true, y_pred)
    bl = fibo_boundary_loss(y_true, y_pred, fib_scales=(1, 2, 3, 5))
    return bce + tv + dl + 0.15 * bl


def make_fibo_wound_loss(boundary_weight=0.0):
    def loss_fn(y_true, y_pred):
        bce = tf.keras.losses.binary_crossentropy(y_true, y_pred)
        bce = tf.reduce_mean(bce)
        tv = tversky_loss(y_true, y_pred, alpha=0.7, beta=0.3)
        dl = dice_loss(y_true, y_pred)
        if boundary_weight > 0:
            bl = fibo_boundary_loss(y_true, y_pred, fib_scales=(1, 2, 3, 5))
            return bce + tv + dl + boundary_weight * bl
        return bce + tv + dl

    return loss_fn


# ============================================================
# CUSTOM LAYERS FOR LOADING .KERAS MODELS
# ============================================================

@tf.keras.utils.register_keras_serializable(package="FiboWound")
class ScaleLayer(layers.Layer):
    """Layer pengganti Lambda untuk golden-ratio skip fusion."""

    def __init__(self, scale=1.0, **kwargs):
        super().__init__(**kwargs)
        self.scale = float(scale)

    def call(self, inputs):
        return inputs * self.scale

    def get_config(self):
        config = super().get_config()
        config.update({"scale": self.scale})
        return config


# Legacy custom layers dari bot/model lama. Tetap disediakan agar model lama masih bisa diload.
class ColorContextGate(Layer):
    def __init__(self, reduction=8, **kwargs):
        super().__init__(**kwargs)
        self.reduction = reduction
        self.gap = GlobalAveragePooling2D()

    def build(self, input_shape):
        c = int(input_shape[-1])
        hidden = max(c // self.reduction, 4)
        self.fc1 = Dense(hidden, activation=tf.nn.gelu)
        self.fc2 = Dense(c, activation="sigmoid")
        super().build(input_shape)

    def call(self, x):
        w = self.gap(x)
        w = self.fc1(w)
        w = self.fc2(w)
        w = tf.reshape(w, [-1, 1, 1, tf.shape(w)[-1]])
        return x * w


class EncoderBlock(Layer):
    def __init__(self, filters, kernel_size=3, rate=0.05, pooling=True, **kwargs):
        super().__init__(**kwargs)
        self.pooling = pooling
        self.conv1 = Conv2D(filters, kernel_size, padding="same", kernel_regularizer=l2(1e-4))
        self.bn1 = BatchNormalization()
        self.conv2 = Conv2D(filters, kernel_size, padding="same", kernel_regularizer=l2(1e-4))
        self.bn2 = BatchNormalization()
        self.pool = MaxPooling2D((2, 2)) if pooling else None
        self.dropout = Dropout(rate)

    def call(self, inputs, training=False):
        x = self.conv1(inputs)
        x = self.bn1(x, training=training)
        x = Activation(tf.nn.gelu)(x)
        x = self.conv2(x)
        x = self.bn2(x, training=training)
        x = Activation(tf.nn.gelu)(x)
        skip = x
        if self.pooling:
            x = self.pool(x)
        x = self.dropout(x, training=training)
        return x, skip


class AttentionGate(Layer):
    def __init__(self, filters, **kwargs):
        super().__init__(**kwargs)
        self.W_g = Conv2D(filters, 1, padding="same")
        self.W_x = Conv2D(filters, 1, padding="same")
        self.psi = Conv2D(1, 1, padding="same", activation="sigmoid")
        self.relu = Activation("relu")
        self.bn = BatchNormalization()

    def call(self, g, x, training=False):
        g1 = self.W_g(g)
        x1 = self.W_x(x)
        psi = self.relu(g1 + x1)
        psi = self.bn(psi, training=training)
        psi = self.psi(psi)
        return Multiply()([x, psi])


class DecoderBlock(Layer):
    def __init__(self, filters, rate=0.05, kernel_size=3, use_attention_gate=True, **kwargs):
        super().__init__(**kwargs)
        self.use_attention_gate = use_attention_gate
        self.up = Conv2DTranspose(filters, kernel_size, strides=2, padding="same")
        self.attention_gate = AttentionGate(filters) if use_attention_gate else None
        self.spatial_attention = Conv2D(1, 1, activation="sigmoid")
        self.conv1 = Conv2D(filters, kernel_size, padding="same", kernel_regularizer=l2(1e-4))
        self.bn1 = BatchNormalization()
        self.drop1 = Dropout(rate)
        self.conv2 = Conv2D(filters, kernel_size, padding="same", kernel_regularizer=l2(1e-4))
        self.bn2 = BatchNormalization()
        self.drop2 = Dropout(rate)

    def call(self, inputs, training=False):
        x, skip = inputs
        x = self.up(x)
        if self.use_attention_gate:
            skip = self.attention_gate(x, skip, training=training)
        x = concatenate([x, skip], axis=-1)
        att = self.spatial_attention(x)
        x = Multiply()([x, att])
        x = self.conv1(x)
        x = self.bn1(x, training=training)
        x = Activation(tf.nn.gelu)(x)
        x = self.drop1(x, training=training)
        x = self.conv2(x)
        x = self.bn2(x, training=training)
        x = Activation(tf.nn.gelu)(x)
        x = self.drop2(x, training=training)
        return x


def get_custom_objects():
    # loss_fn disediakan untuk model yang tersimpan dengan closure make_fibo_wound_loss.
    return {
        "ScaleLayer": ScaleLayer,
        "FiboWound>ScaleLayer": ScaleLayer,
        "fibo_wound_loss": fibo_wound_loss,
        "fibo_boundary_loss": fibo_boundary_loss,
        "dice_loss": dice_loss,
        "tversky_loss": tversky_loss,
        "dice_coefficient": dice_coefficient,
        "jaccard_index": jaccard_index,
        "precision_metric": precision_metric,
        "recall_metric": recall_metric,
        "loss_fn": make_fibo_wound_loss(boundary_weight=0.15),
        "EncoderBlock": EncoderBlock,
        "DecoderBlock": DecoderBlock,
        "AttentionGate": AttentionGate,
        "ColorContextGate": ColorContextGate,
    }


# ============================================================
# GLOBAL MODEL REGISTRY
# ============================================================

MODELS = OrderedDict()
MODEL_INFO = OrderedDict()


def load_ablation_models():
    """Load semua model ablation yang tersedia di ABLATION_MODEL_PATHS."""
    MODELS.clear()
    MODEL_INFO.clear()

    for exp_name, model_path in ABLATION_MODEL_PATHS.items():
        if not os.path.exists(model_path):
            logging.warning("Model skipped, file not found: %s -> %s", exp_name, model_path)
            continue

        logging.info("Loading model: %s -> %s", exp_name, model_path)
        model = load_model(
            model_path,
            custom_objects=get_custom_objects(),
            compile=False,
            safe_mode=False,
        )

        MODELS[exp_name] = model
        MODEL_INFO[exp_name] = {
            "path": model_path,
            "params": int(model.count_params()),
            "params_million": float(model.count_params() / 1e6),
        }

        # Warm-up ringan agar inference pertama tidak terlalu bias.
        dummy = np.zeros((1, IMG_SIZE, IMG_SIZE, 3), dtype=np.float32)
        _ = model.predict(dummy, verbose=0)

    if len(MODELS) == 0:
        configured = "\n".join([f"- {k}: {v}" for k, v in ABLATION_MODEL_PATHS.items()])
        raise FileNotFoundError(
            "Tidak ada model ablation yang berhasil dimuat. "
            "Periksa ABLATION_MODEL_PATHS. Path yang dikonfigurasi:\n" + configured
        )

    logging.info("Total loaded ablation models: %d", len(MODELS))


# ============================================================
# IMAGE PROCESSING
# ============================================================

def safe_name(text):
    return "".join(ch if ch.isalnum() or ch in "-_" else "_" for ch in text)


def preprocess_image(image_path):
    img = Image.open(image_path).convert("RGB")
    original_size = img.size
    img_resized = img.resize((IMG_SIZE, IMG_SIZE))
    arr = np.array(img_resized).astype(np.float32) / 255.0
    arr = np.expand_dims(arr, axis=0)
    return img, arr, original_size


def squeeze_prediction(pred):
    if isinstance(pred, list):
        pred = pred[0]
    pred = np.asarray(pred)
    pred = pred[0]
    pred = np.squeeze(pred)

    # Jika ada model multi-channel, ambil channel terakhir sebagai fallback.
    if pred.ndim == 3:
        pred = pred[..., -1]

    pred = np.clip(pred.astype(np.float32), 0.0, 1.0)
    return pred


def resize_prob_to_original(pred_prob, original_img):
    pred_prob = np.squeeze(pred_prob)
    pred_uint8 = (np.clip(pred_prob, 0.0, 1.0) * 255).astype(np.uint8)
    w, h = original_img.size
    pred_resized = Image.fromarray(pred_uint8).resize((w, h), resample=Image.BILINEAR)
    pred_resized = np.array(pred_resized).astype(np.float32) / 255.0
    return pred_resized


def create_binary_mask_image(pred_prob_original, threshold):
    mask_bin = (pred_prob_original >= threshold).astype(np.uint8) * 255
    return Image.fromarray(mask_bin)


def create_overlay(original_img, mask_img, alpha=0.4):
    original_img = original_img.convert("RGB")
    mask_img = mask_img.convert("L")
    red_layer = Image.new("RGB", original_img.size, (255, 0, 0))
    overlay = Image.composite(red_layer, original_img, mask_img)
    blended = Image.blend(original_img, overlay, alpha)
    return blended


def create_multiclass_overlay_from_prob(original_img, pred_prob_original, threshold=0.5, alpha=0.4):
    """Hijau = non-wound/tissue, merah = wound."""
    original_np = np.array(original_img.convert("RGB"))
    mask = (pred_prob_original >= threshold)

    color_overlay = np.zeros_like(original_np)
    color_overlay[~mask] = [0, 255, 0]
    color_overlay[mask] = [255, 0, 0]

    blended = (original_np * (1 - alpha) + color_overlay * alpha).astype(np.uint8)
    return Image.fromarray(blended)


def create_uncertainty_map(pred_prob_original):
    uncertainty = 1.0 - np.abs(pred_prob_original - 0.5) * 2.0
    uncertainty = np.clip(uncertainty, 0.0, 1.0)
    heatmap = (uncertainty * 255).astype(np.uint8)
    return Image.fromarray(heatmap)


def overlay_uncertainty(original_img, uncertainty_map, alpha=0.5):
    original_np = np.array(original_img.convert("RGB"))
    heatmap = np.array(uncertainty_map.convert("L"))

    if heatmap.shape[:2] != original_np.shape[:2]:
        heatmap = np.array(
            Image.fromarray(heatmap).resize(
                (original_np.shape[1], original_np.shape[0]),
                resample=Image.BILINEAR,
            )
        )

    heatmap_color = np.zeros_like(original_np)
    heatmap_color[..., 0] = heatmap
    blended = (original_np * (1 - alpha) + heatmap_color * alpha).astype(np.uint8)
    return Image.fromarray(blended)


def boundary_sharpness(mask_bin):
    """Semakin besar, batas mask cenderung semakin tegas/bertekstur."""
    mask = mask_bin.astype(np.float32)
    dx = sobel(mask, axis=0)
    dy = sobel(mask, axis=1)
    grad = np.sqrt(dx ** 2 + dy ** 2)
    return float(np.mean(grad))


def run_single_model_inference(exp_name, model, x, original_img, threshold):
    start = time.perf_counter()
    pred_raw = model.predict(x, verbose=0)
    inference_time_ms = (time.perf_counter() - start) * 1000.0

    pred_model_size = squeeze_prediction(pred_raw)
    pred_original = resize_prob_to_original(pred_model_size, original_img)
    mask_img = create_binary_mask_image(pred_original, threshold)
    overlay_img = create_multiclass_overlay_from_prob(original_img, pred_original, threshold=threshold)
    uncertainty_map = create_uncertainty_map(pred_original)
    uncertainty_overlay = overlay_uncertainty(original_img, uncertainty_map)

    pred_bin = (pred_original >= threshold).astype(np.uint8)
    wound_pixel_area = int(np.sum(pred_bin > 0))
    total_pixel_area = int(pred_bin.shape[0] * pred_bin.shape[1])
    wound_ratio = float(wound_pixel_area / total_pixel_area * 100.0)

    uncertainty = 1.0 - np.abs(pred_original - 0.5) * 2.0
    mean_uncertainty = float(np.mean(np.clip(uncertainty, 0.0, 1.0)))
    mean_probability = float(np.mean(pred_original))
    sharpness = boundary_sharpness(pred_bin)

    return {
        "experiment": exp_name,
        "pred_prob": pred_original,
        "mask_img": mask_img,
        "overlay_img": overlay_img,
        "uncertainty_overlay": uncertainty_overlay,
        "wound_area_percent": wound_ratio,
        "wound_pixel_area": wound_pixel_area,
        "total_pixel_area": total_pixel_area,
        "mean_probability": mean_probability,
        "mean_uncertainty": mean_uncertainty,
        "boundary_sharpness": sharpness,
        "inference_time_ms": float(inference_time_ms),
        "params_million": MODEL_INFO[exp_name]["params_million"],
        "model_path": MODEL_INFO[exp_name]["path"],
        "threshold": float(threshold),
    }


def save_result_files(job_dir, result):
    exp_safe = safe_name(result["experiment"])
    mask_path = os.path.join(job_dir, f"{exp_safe}_mask.png")
    overlay_path = os.path.join(job_dir, f"{exp_safe}_overlay.png")
    uncertainty_path = os.path.join(job_dir, f"{exp_safe}_uncertainty.png")

    result["mask_img"].save(mask_path)
    result["overlay_img"].save(overlay_path)
    result["uncertainty_overlay"].save(uncertainty_path)

    result["mask_path"] = mask_path
    result["overlay_path"] = overlay_path
    result["uncertainty_path"] = uncertainty_path
    return result


def save_comparison_csv(job_dir, results):
    csv_path = os.path.join(job_dir, "ablation_telegram_comparison.csv")
    fieldnames = [
        "experiment",
        "threshold",
        "wound_area_percent",
        "wound_pixel_area",
        "total_pixel_area",
        "mean_probability",
        "mean_uncertainty",
        "boundary_sharpness",
        "inference_time_ms",
        "params_million",
        "model_path",
    ]

    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for r in results:
            writer.writerow({k: r[k] for k in fieldnames})

    return csv_path


def make_comparison_grid(original_img, results, title="Ablation comparison"):
    """Membuat grid: original + overlay semua model."""
    images = [("Original", original_img.convert("RGB"))]
    for r in results:
        label = (
            f"{r['experiment']}\n"
            f"Area {r['wound_area_percent']:.2f}% | "
            f"{r['inference_time_ms']:.1f} ms"
        )
        images.append((label, r["overlay_img"].convert("RGB")))

    n = len(images)
    cols = min(3, n)
    rows = int(np.ceil(n / cols))

    cell_w, cell_h = 360, 360
    label_h = 64
    pad = 12
    title_h = 44

    grid_w = cols * cell_w + (cols + 1) * pad
    grid_h = title_h + rows * (cell_h + label_h) + (rows + 1) * pad
    canvas = Image.new("RGB", (grid_w, grid_h), "white")
    draw = ImageDraw.Draw(canvas)

    try:
        font_title = ImageFont.truetype("DejaVuSans-Bold.ttf", 22)
        font_label = ImageFont.truetype("DejaVuSans.ttf", 14)
    except Exception:
        font_title = ImageFont.load_default()
        font_label = ImageFont.load_default()

    draw.text((pad, 10), title, fill=(0, 0, 0), font=font_title)

    for idx, (label, img) in enumerate(images):
        row = idx // cols
        col = idx % cols
        x0 = pad + col * (cell_w + pad)
        y0 = title_h + pad + row * (cell_h + label_h + pad)

        img_thumb = img.copy()
        img_thumb.thumbnail((cell_w, cell_h), Image.LANCZOS)
        tile = Image.new("RGB", (cell_w, cell_h), (245, 245, 245))
        tx = (cell_w - img_thumb.width) // 2
        ty = (cell_h - img_thumb.height) // 2
        tile.paste(img_thumb, (tx, ty))
        canvas.paste(tile, (x0, y0))

        draw.multiline_text(
            (x0, y0 + cell_h + 5),
            label,
            fill=(0, 0, 0),
            font=font_label,
            spacing=2,
        )

    return canvas


def build_metrics_text(results):
    lines = []
    lines.append("Ablation inference comparison")
    lines.append("-" * 76)
    lines.append(
        f"{'Model':30s} {'Area%':>8s} {'Unc.':>7s} {'Sharp':>8s} {'ms/img':>8s} {'Param(M)':>9s}"
    )
    lines.append("-" * 76)

    for r in sorted(results, key=lambda x: x["inference_time_ms"]):
        model_name = r["experiment"][:30]
        lines.append(
            f"{model_name:30s} "
            f"{r['wound_area_percent']:8.2f} "
            f"{r['mean_uncertainty']:7.4f} "
            f"{r['boundary_sharpness']:8.4f} "
            f"{r['inference_time_ms']:8.1f} "
            f"{r['params_million']:9.3f}"
        )

    fastest = min(results, key=lambda x: x["inference_time_ms"])
    lowest_unc = min(results, key=lambda x: x["mean_uncertainty"])
    smallest_model = min(results, key=lambda x: x["params_million"])

    lines.append("-" * 76)
    lines.append(f"Fastest inference : {fastest['experiment']} ({fastest['inference_time_ms']:.1f} ms/img)")
    lines.append(f"Lowest uncertainty: {lowest_unc['experiment']} ({lowest_unc['mean_uncertainty']:.4f})")
    lines.append(f"Smallest model    : {smallest_model['experiment']} ({smallest_model['params_million']:.3f} M params)")
    lines.append("")
    lines.append("Catatan: Dice/IoU/Precision/Recall hanya bisa dihitung jika ada ground-truth mask.")
    lines.append("Di Telegram image-only, metrik di atas adalah metrik inference/visual comparison.")
    return "\n".join(lines)


def get_user_threshold(context):
    threshold = context.user_data.get("threshold", DEFAULT_THRESHOLD)
    try:
        threshold = float(threshold)
    except Exception:
        threshold = DEFAULT_THRESHOLD
    return float(np.clip(threshold, 0.01, 0.99))


def get_user_mode(context):
    return context.user_data.get("mode", "compare" if len(MODELS) > 1 else "single")


def get_selected_model_name(context):
    selected = context.user_data.get("selected_model")
    if selected in MODELS:
        return selected
    return next(iter(MODELS.keys()))


# ============================================================
# TELEGRAM COMMAND HANDLERS
# ============================================================

async def start(update: Update, context: ContextTypes.DEFAULT_TYPE):
    loaded_names = ", ".join(MODELS.keys())
    text = (
        "Welcome. Send a wound image to compare ablation-test segmentation models.\n\n"
        f"Loaded models: {loaded_names}\n"
        f"Default threshold: {DEFAULT_THRESHOLD:.2f}\n\n"
        "Commands:\n"
        "/models - show loaded models\n"
        "/compare - run all loaded ablation models\n"
        "/single <model_name> - run one selected model\n"
        "/threshold <0.01-0.99> - change segmentation threshold\n"
        "/clear - remove temporary files\n\n"
        "Research-use notice: this system is not intended to replace clinical diagnosis."
    )
    await update.message.reply_text(text)


async def help_command(update: Update, context: ContextTypes.DEFAULT_TYPE):
    text = (
        "Usage:\n"
        "1. Pastikan model .keras hasil ablation sudah ada di ABLATION_MODEL_PATHS.\n"
        "2. Jalankan /models untuk mengecek model yang berhasil dimuat.\n"
        "3. Jalankan /compare lalu kirim foto luka untuk membandingkan semua model.\n"
        "4. Jalankan /single A5_full_fibowound untuk inference satu model saja.\n\n"
        "Output compare: grid overlay, tabel metrik inference, dan file CSV.\n"
        "Output single: mask, overlay, uncertainty map, dan metrik ringkas."
    )
    await update.message.reply_text(text)


async def models_command(update: Update, context: ContextTypes.DEFAULT_TYPE):
    threshold = get_user_threshold(context)
    mode = get_user_mode(context)
    selected = get_selected_model_name(context)

    lines = [
        "Loaded ablation models:",
        f"Mode      : {mode}",
        f"Selected  : {selected}",
        f"Threshold : {threshold:.2f}",
        "",
    ]

    for name, info in MODEL_INFO.items():
        mark = "*" if name == selected else "-"
        lines.append(f"{mark} {name}")
        lines.append(f"  Params: {info['params_million']:.3f} M")
        lines.append(f"  Path  : {info['path']}")

    await update.message.reply_text("\n".join(lines))


async def compare_command(update: Update, context: ContextTypes.DEFAULT_TYPE):
    context.user_data["mode"] = "compare"
    await update.message.reply_text(
        f"Mode changed to compare. Send a wound image; I will run {len(MODELS)} loaded ablation model(s)."
    )


async def single_command(update: Update, context: ContextTypes.DEFAULT_TYPE):
    if len(context.args) == 0:
        names = "\n".join(MODELS.keys())
        await update.message.reply_text(
            "Please provide a model name. Example:\n"
            "/single A5_full_fibowound\n\n"
            f"Available models:\n{names}"
        )
        return

    name = " ".join(context.args).strip()
    if name not in MODELS:
        names = "\n".join(MODELS.keys())
        await update.message.reply_text(f"Model not found: {name}\n\nAvailable models:\n{names}")
        return

    context.user_data["mode"] = "single"
    context.user_data["selected_model"] = name
    await update.message.reply_text(f"Single-model mode selected: {name}")


async def threshold_command(update: Update, context: ContextTypes.DEFAULT_TYPE):
    if len(context.args) == 0:
        await update.message.reply_text(
            f"Current threshold: {get_user_threshold(context):.2f}\n"
            "Use: /threshold 0.50"
        )
        return

    try:
        threshold = float(context.args[0])
        if not 0.01 <= threshold <= 0.99:
            raise ValueError
    except Exception:
        await update.message.reply_text("Threshold must be a number between 0.01 and 0.99. Example: /threshold 0.50")
        return

    context.user_data["threshold"] = threshold
    await update.message.reply_text(f"Segmentation threshold changed to {threshold:.2f}")


async def clear_chat(update: Update, context: ContextTypes.DEFAULT_TYPE):
    try:
        if os.path.exists(TEMP_DIR):
            shutil.rmtree(TEMP_DIR)
        os.makedirs(TEMP_DIR, exist_ok=True)
        await update.message.reply_text("Temporary images and comparison CSV files have been removed.")
    except Exception as e:
        logging.exception("Failed to clear temp directory")
        await update.message.reply_text(f"Failed to clear temporary files: {e}")


# ============================================================
# PHOTO HANDLER
# ============================================================

async def handle_photo(update: Update, context: ContextTypes.DEFAULT_TYPE):
    try:
        mode = get_user_mode(context)
        threshold = get_user_threshold(context)

        if mode == "compare":
            selected_items = list(MODELS.items())
        else:
            selected_name = get_selected_model_name(context)
            selected_items = [(selected_name, MODELS[selected_name])]

        if len(selected_items) > MAX_MODELS_TO_SEND_IN_SINGLE_BATCH:
            selected_items = selected_items[:MAX_MODELS_TO_SEND_IN_SINGLE_BATCH]

        await update.message.reply_text(
            f"Image received. Running {len(selected_items)} model(s) with threshold={threshold:.2f}..."
        )

        photo = update.message.photo[-1]
        file = await context.bot.get_file(photo.file_id)

        job_id = uuid.uuid4().hex[:12]
        job_dir = os.path.join(TEMP_DIR, job_id)
        os.makedirs(job_dir, exist_ok=True)

        input_path = os.path.join(job_dir, "input.jpg")
        await file.download_to_drive(input_path)

        original_img, x, _ = preprocess_image(input_path)

        results = []
        for exp_name, model in selected_items:
            result = run_single_model_inference(
                exp_name=exp_name,
                model=model,
                x=x,
                original_img=original_img,
                threshold=threshold,
            )
            result = save_result_files(job_dir, result)
            results.append(result)

        csv_path = save_comparison_csv(job_dir, results)

        if mode == "compare":
            grid = make_comparison_grid(
                original_img,
                results,
                title=f"Ablation comparison | threshold={threshold:.2f}",
            )
            grid_path = os.path.join(job_dir, "ablation_comparison_grid.png")
            grid.save(grid_path)

            await update.message.reply_photo(
                photo=open(grid_path, "rb"),
                caption="Ablation overlay comparison"
            )

            metrics_text = build_metrics_text(results)
            await update.message.reply_text(f"<pre>{html.escape(metrics_text)}</pre>", parse_mode="HTML")

            with open(csv_path, "rb") as f:
                await update.message.reply_document(
                    document=f,
                    filename="ablation_telegram_comparison.csv",
                    caption="CSV comparison result"
                )

        else:
            r = results[0]
            caption = (
                f"{r['experiment']}\n"
                f"Wound area: {r['wound_area_percent']:.2f}%\n"
                f"Mean uncertainty: {r['mean_uncertainty']:.4f}\n"
                f"Boundary sharpness: {r['boundary_sharpness']:.4f}\n"
                f"Inference time: {r['inference_time_ms']:.1f} ms\n"
                f"Params: {r['params_million']:.3f} M\n"
                f"Threshold: {threshold:.2f}"
            )

            with open(r["mask_path"], "rb") as f:
                await update.message.reply_photo(photo=f, caption=f"Predicted mask | {r['experiment']}")

            with open(r["overlay_path"], "rb") as f:
                await update.message.reply_photo(photo=f, caption=caption)

            with open(r["uncertainty_path"], "rb") as f:
                await update.message.reply_photo(photo=f, caption="Uncertainty map")

            with open(csv_path, "rb") as f:
                await update.message.reply_document(
                    document=f,
                    filename="single_model_inference_result.csv",
                    caption="CSV inference result"
                )

    except Exception as e:
        logging.exception("Error while processing Telegram photo")
        await update.message.reply_text(f"An error occurred while processing the image:\n{e}")


async def handle_non_photo(update: Update, context: ContextTypes.DEFAULT_TYPE):
    await update.message.reply_text(
        "Please send a wound image as a Telegram photo, or use /models, /compare, /single, /threshold."
    )


# ============================================================
# MAIN
# ============================================================

def main():
    if not BOT_TOKEN:
        raise RuntimeError(
            "TELEGRAM_BOT_TOKEN is empty. Set it first, for example:\n"
            "Windows CMD: set TELEGRAM_BOT_TOKEN=YOUR_TOKEN\n"
            "Linux/macOS: export TELEGRAM_BOT_TOKEN=YOUR_TOKEN"
        )

    load_ablation_models()

    app = ApplicationBuilder().token(BOT_TOKEN).build()
    app.add_handler(CommandHandler("start", start))
    app.add_handler(CommandHandler("help", help_command))
    app.add_handler(CommandHandler("models", models_command))
    app.add_handler(CommandHandler("compare", compare_command))
    app.add_handler(CommandHandler("single", single_command))
    app.add_handler(CommandHandler("threshold", threshold_command))
    app.add_handler(CommandHandler("clear", clear_chat))
    app.add_handler(MessageHandler(filters.PHOTO, handle_photo))
    app.add_handler(MessageHandler(~filters.PHOTO, handle_non_photo))

    print("Telegram ablation wound segmentation bot is running...")
    print("Loaded models:")
    for name, info in MODEL_INFO.items():
        print(f"- {name}: {info['params_million']:.3f} M params | {info['path']}")

    app.run_polling()


if __name__ == "__main__":
    main()
