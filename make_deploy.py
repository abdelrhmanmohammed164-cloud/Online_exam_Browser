"""
Builds the deploy/ folder: only the files the online server needs (about 70 MB),
without the training data, the old results or anything else from the two projects.
Run it again after registering new people in project_DSP or changing the questions or the site.

    python3.14 make_deploy.py
"""
import os
import shutil

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "deploy")
DSP = os.path.join(HERE, "project_DSP")

FILES = ["server.py", "wsgi.py", "Dockerfile", "requirements-server.txt", "exam/questions.json"]
DSP_FILES = ["app.py", "live_camera.py", "live_model.pkl", "names.json", "users.json", "lookalikes.json",
             "settings.json", "face_detection_yunet_2023mar.onnx", "face_recognition_sface_2021dec.onnx",
             "haarcascade_frontalface_default.xml", "LICENSE-SFace.txt"]
DSP_FOLDERS = ["ORL_faces", "anti_spoof"]


def copy(src, dst):
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    shutil.copy2(src, dst)


def main():
    if os.path.exists(OUT):                      # start clean: move the old one aside
        old = OUT + "_old"
        n = 1
        while os.path.exists(f"{old}{n}"):
            n += 1
        os.rename(OUT, f"{old}{n}")
    for f in FILES:
        copy(os.path.join(HERE, f), os.path.join(OUT, f))
    shutil.copytree(os.path.join(HERE, "web"), os.path.join(OUT, "web"))
    for f in DSP_FILES:
        if os.path.exists(os.path.join(DSP, f)):
            copy(os.path.join(DSP, f), os.path.join(OUT, "project_DSP", f))
    for d in DSP_FOLDERS:
        shutil.copytree(os.path.join(DSP, d), os.path.join(OUT, "project_DSP", d),
                        ignore=shutil.ignore_patterns(".DS_Store"))
    size = sum(os.path.getsize(os.path.join(r, f)) for r, _, fs in os.walk(OUT) for f in fs)
    print(f"deploy/ is ready: {size / 1e6:.0f} MB")


if __name__ == "__main__":
    main()
