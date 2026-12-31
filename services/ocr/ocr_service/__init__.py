"""OCR service for handwritten digits (+, -, 0-9).

Wraps the Keras CTC model from the eik_character_sheet project as a standalone
HTTP service: send an image, receive the recognized number.
"""
