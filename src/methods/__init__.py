"""Training and prediction methods that `src.classifier.ImageClassifier` switches on by a parameter."""
from .gm_regularizer import GMRegularizer
from .label_drift import LabelDriftAdapter
from .mc_dropout import enable_mc_dropout, predict_with_uncertainty
from .self_paced import SelfPacedDataset
