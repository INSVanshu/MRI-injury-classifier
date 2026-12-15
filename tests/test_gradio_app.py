import numpy as np
from app.gradio_app import predict, preprocess


def test_preprocess_grayscale_and_rgb():
    for img in (np.random.randint(0, 255, (256, 256), dtype=np.uint8),
                np.random.randint(0, 255, (256, 256, 3), dtype=np.uint8)):
        x, gray = preprocess(img)
        assert x.shape == (1, 3, 224, 224)
        assert gray.shape == (256, 256)


def test_missing_checkpoint_gives_message():
    out, text = predict(np.zeros((256, 256), dtype=np.uint8), "acl", "no-such-plane")
    assert out is None and "No checkpoint" in text