"""
LLM-based recommendation engine using Flan-T5.

Generates natural-language descriptions and personalised tips for the
hairstyle / hair-colour recommendations produced by the rule-based modules.
"""

from __future__ import annotations

import torch
from transformers import T5ForConditionalGeneration, T5Tokenizer


class RecommendationEngine:
    MODEL_ID = "google/flan-t5-base"

    def __init__(self):
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        print(f"[Recommendation] Loading {self.MODEL_ID} on {self.device} …")
        self.tokenizer = T5Tokenizer.from_pretrained(self.MODEL_ID)
        self.model = T5ForConditionalGeneration.from_pretrained(self.MODEL_ID).to(self.device)
        self.model.eval()
        print("[Recommendation] Model ready.")

    def _generate(self, prompt: str, max_new_tokens: int = 120) -> str:
        inputs = self.tokenizer(
            prompt,
            return_tensors="pt",
            truncation=True,
            max_length=512,
        ).to(self.device)
        with torch.no_grad():
            output_ids = self.model.generate(
                **inputs,
                max_new_tokens=max_new_tokens,
                num_beams=4,
                early_stopping=True,
                repetition_penalty=1.3,
            )
        return self.tokenizer.decode(output_ids[0], skip_special_tokens=True)

    def enrich_hairstyle_recommendation(
        self,
        face_shape: str,
        hairstyle_name: str,
        base_description: str,
    ) -> str:
        """Generate a personalised one-paragraph description for a hairstyle."""
        prompt = (
            f"You are a professional hairstylist. "
            f"A woman has a {face_shape} face shape. "
            f"Explain in 2-3 sentences why the '{hairstyle_name}' hairstyle is ideal for her and "
            f"give one specific styling tip. Base: {base_description}"
        )
        return self._generate(prompt)

    def enrich_hair_color_recommendation(
        self,
        skin_tone: str,
        undertone: str,
        color_name: str,
        base_description: str,
    ) -> str:
        """Generate a personalised one-paragraph description for a hair colour."""
        prompt = (
            f"You are a professional hair colourist. "
            f"A woman has {skin_tone} skin tone with {undertone} undertones. "
            f"Explain in 2-3 sentences why '{color_name}' hair colour suits her and "
            f"give one specific maintenance tip. Base: {base_description}"
        )
        return self._generate(prompt)

    def generate_overall_summary(
        self,
        face_shape: str | None = None,
        skin_tone: str | None = None,
        undertone: str | None = None,
    ) -> str:
        """Generate a concise summary card for the analysis results."""
        parts = []
        if face_shape:
            parts.append(f"face shape: {face_shape}")
        if skin_tone:
            parts.append(f"skin tone: {skin_tone} ({undertone or 'neutral'} undertone)")
        desc = ", ".join(parts) if parts else "unknown features"
        prompt = (
            f"A woman has the following features — {desc}. "
            f"Write a warm, encouraging 2-sentence summary for her HairVista AI profile card, "
            f"highlighting what makes her features unique and beautiful."
        )
        return self._generate(prompt)


_instance: RecommendationEngine | None = None


def get_recommendation_engine() -> RecommendationEngine:
    global _instance
    if _instance is None:
        _instance = RecommendationEngine()
    return _instance
