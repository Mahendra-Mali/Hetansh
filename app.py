import streamlit as st
import os
import sys
import subprocess
import bz2
import torch
import torchvision.transforms as transforms
from argparse import Namespace

st.set_page_config(page_title="Face Aging / De-Aging (SAM)", layout="wide")

REPO_DIR = "SAM"
MODEL_PATH = os.path.join(REPO_DIR, "pretrained_models", "sam_ffhq_aging.pt")
PREDICTOR_PATH = os.path.join(REPO_DIR, "shape_predictor_68_face_landmarks.dat")
MODEL_URL = "https://huggingface.co/thang101020/aging/resolve/main/sam_ffhq_aging.pt"
PREDICTOR_URL = "http://dlib.net/files/shape_predictor_68_face_landmarks.dat.bz2"

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


def run_cmd(cmd):
    subprocess.run(cmd, shell=True, check=True)


@st.cache_resource(show_spinner=False)
def setup_repo():
    """Clone the SAM repo once (if not already present) and make it importable."""
    if not os.path.exists(REPO_DIR):
        run_cmd(f"git clone --depth 1 https://github.com/yuval-alaluf/SAM.git {REPO_DIR}")
    if REPO_DIR not in sys.path:
        sys.path.append(REPO_DIR)
    return True


@st.cache_resource(show_spinner=False)
def download_assets():
    os.makedirs(os.path.dirname(MODEL_PATH), exist_ok=True)

    if not os.path.exists(MODEL_PATH) or os.path.getsize(MODEL_PATH) < 10**9:
        with st.spinner("Downloading aging model (~2.3GB, first run only)..."):
            run_cmd(f'wget -q "{MODEL_URL}" -O "{MODEL_PATH}"')

    if not os.path.exists(PREDICTOR_PATH):
        with st.spinner("Downloading face landmark predictor..."):
            bz2_path = PREDICTOR_PATH + ".bz2"
            run_cmd(f'wget -q "{PREDICTOR_URL}" -O "{bz2_path}"')
            with bz2.BZ2File(bz2_path) as f_in, open(PREDICTOR_PATH, "wb") as f_out:
                f_out.write(f_in.read())
            os.remove(bz2_path)

    return True


@st.cache_resource(show_spinner=False)
def load_model():
    from models.psp import pSp

    ckpt = torch.load(MODEL_PATH, map_location="cpu")
    opts = ckpt["opts"]
    opts["checkpoint_path"] = MODEL_PATH
    opts["device"] = DEVICE
    opts = Namespace(**opts)

    net = pSp(opts)
    net.eval()
    net.to(DEVICE)
    return net


@st.cache_resource(show_spinner=False)
def load_predictor():
    import dlib
    return dlib.shape_predictor(PREDICTOR_PATH)


def align(image_path, predictor):
    from scripts.align_all_parallel import align_face
    return align_face(filepath=image_path, predictor=predictor)


def generate(net, aligned_image, target_ages):
    img_transforms = transforms.Compose([
        transforms.Resize((256, 256)),
        transforms.ToTensor(),
        transforms.Normalize([0.5, 0.5, 0.5], [0.5, 0.5, 0.5])
    ])
    transformed = img_transforms(aligned_image.convert("RGB"))

    results = {}
    progress = st.progress(0, text="Generating...")
    for i, age in enumerate(target_ages):
        age_channel = torch.full((1, 256, 256), age / 100.0)
        model_input = torch.cat([transformed, age_channel], dim=0).unsqueeze(0)
        with torch.no_grad():
            output = net(model_input.to(DEVICE).float(), randomize_noise=False, resize=False)
        out_img = ((output[0].cpu().detach() + 1) / 2).clamp(0, 1)
        results[age] = transforms.ToPILImage()(out_img)
        progress.progress((i + 1) / len(target_ages), text=f"Generated age {age}")
    progress.empty()
    return results


def main():
    st.title("Face Aging / De-Aging")
    st.caption(
        "Upload a face photo and see it transformed across ages, powered by SAM "
        "(Style-based Age Manipulation, Alaluf et al., SIGGRAPH 2021)."
    )

    if DEVICE == "cpu":
        st.warning(
            "No GPU detected on this server. This model (StyleGAN2-based) will run "
            "very slowly on CPU — potentially minutes per image. For a smooth "
            "experience, deploy this app on GPU-backed hardware.",
            icon="⚠️"
        )

    setup_repo()
    download_assets()

    with st.spinner("Loading model into memory (first run only)..."):
        net = load_model()
        predictor = load_predictor()

    uploaded_file = st.file_uploader("Upload a face photo", type=["jpg", "jpeg", "png"])

    default_ages = [0, 10, 20, 30, 40, 50, 60, 70, 80, 90, 100]
    selected_ages = st.multiselect(
        "Target ages to generate",
        options=default_ages,
        default=[10, 30, 50, 70, 90]
    )

    if uploaded_file is not None:
        st.image(uploaded_file, caption="Original upload", width=250)

        if st.button("Generate", type="primary", disabled=len(selected_ages) == 0):
            temp_path = "temp_upload.jpg"
            with open(temp_path, "wb") as f:
                f.write(uploaded_file.getbuffer())

            with st.spinner("Aligning face..."):
                try:
                    aligned = align(temp_path, predictor)
                except Exception as e:
                    st.error(f"Could not detect a face in this image: {e}")
                    return

            aligned = aligned.resize((256, 256))
            st.image(aligned, caption="Aligned crop used for generation", width=250)

            results = generate(net, aligned, sorted(selected_ages))

            st.subheader("Results")
            cols = st.columns(len(results))
            for col, (age, img) in zip(cols, results.items()):
                with col:
                    st.image(img, caption=f"Age {age}", use_container_width=True)
                    buf_path = f"result_age_{age}.jpg"
                    img.save(buf_path)
                    with open(buf_path, "rb") as f:
                        st.download_button(
                            f"Download age {age}",
                            f,
                            file_name=f"age_{age}.jpg",
                            mime="image/jpeg"
                        )


if __name__ == "__main__":
    main()
