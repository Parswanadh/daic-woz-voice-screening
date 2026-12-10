"""Model packages (Agents 3-4 own the implementations; Agent 5 added this
package marker as the integration seam so `src.models.*` imports work as a
regular package instead of relying solely on sys.path insertion of
src/models/ by scripts).

Canonical entries:
- classical:  src.models.classical.DepressionClassifier / predict_audio
- deep audio: src.models.deep_audio.DeepAudioPredictor / predict_audio
- text:       src.models.text_sentiment.predict_text_sentiment

Imports stay lazy/side-effect free here on purpose: the concrete modules
guard their optional dependencies (torch/transformers/librosa/xgboost).
"""
