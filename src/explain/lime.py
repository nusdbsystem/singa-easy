"""LIME for images: the super-pixels that speak for the predicted class.

Method: Ribeiro et al., "Why Should I Trust You? Explaining the Predictions of Any Classifier", KDD 2016.
"""
import numpy as np
import torch
from lime.lime_image import LimeImageExplainer
from skimage.segmentation import find_boundaries


def lime_mask(model, image, transform, samples=100, features=5, seed=None):
    """The `features` most important super-pixels as a boolean array [h, w].

    image       RGB image as a uint8 array [h, w, 3]
    transform   turns such an array into the input of the model, a tensor [3, h, w]
    samples     variants of the image, with some super-pixels hidden, that the model has to classify
    """
    device = next(model.parameters()).device

    @torch.no_grad()
    def probabilities(images):
        batch = torch.stack([transform(np.uint8(i)) for i in images]).to(device)
        return model(batch).softmax(1).cpu().numpy()

    model.eval()
    explanation = LimeImageExplainer(random_state=seed).explain_instance(
        np.asarray(image), probabilities, top_labels=1, hide_color=0, num_samples=samples, random_seed=seed)
    return explanation.get_image_and_mask(explanation.top_labels[0], positive_only=True, num_features=features)[1] > 0


def outline(mask, color=(255, 214, 10)):
    """The borders of a mask as a transparent RGBA image, to lay over the picture."""
    picture = np.zeros((*mask.shape, 4), np.uint8)
    picture[find_boundaries(mask, mode="thick")] = (*color, 255)
    return picture
