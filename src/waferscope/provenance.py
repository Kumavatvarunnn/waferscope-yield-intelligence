"""Evidence labels.

Every number the project reports belongs to exactly one of these categories. The app shows
the label next to each panel so that a synthetic value or a model output is never mistaken
for a fab measurement.
"""

from enum import Enum


class Provenance(Enum):
    REAL = ("Real data", "Observed in the public WM-811K wafer map dataset.")
    SYNTHETIC = ("Synthetic data", "Produced by WaferScope's generator. Not a fab measurement.")
    CALCULATED = ("Calculated", "Computed by a stated formula from the data shown.")
    MODEL = ("Model prediction", "Output of a trained classifier. It can be wrong.")
    HYPOTHESIS = ("Hypothesis", "An engineering idea to test. Not an established cause.")

    @property
    def label(self) -> str:
        return self.value[0]

    @property
    def description(self) -> str:
        return self.value[1]
