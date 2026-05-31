def build_mask(image, threshold=100):
    return image > threshold


def get_bbox(mask):
    raise NotImplementedError("Implement bbox extraction here.")
