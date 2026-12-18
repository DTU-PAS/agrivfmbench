NORMS = {
    "imagenet": ((0.485, 0.456, 0.406), (0.229, 0.224, 0.225)),
    "half": ((0.5, 0.5, 0.5), (0.5, 0.5, 0.5)),
    "leafvision": ((0.4371, 0.5177, 0.3476), (0.1789, 0.1545, 0.1923)),
    "sslplant": ((0.429, 0.459, 0.328), (0.221, 0.215, 0.221)),
}


def mean_std(norm="imagenet"):
    return NORMS[norm or "imagenet"]
