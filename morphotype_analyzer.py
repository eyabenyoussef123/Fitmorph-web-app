import os
import cv2
import numpy as np
import pandas as pd
from PIL import Image
import mediapipe as mp
import math
import json
import logging
from gemini_integration import GeminiPlanGenerator

logger = logging.getLogger(__name__)

class MorphotypeAnalyzer:
    def __init__(self):
        self.mp_pose = mp.solutions.pose
        self.pose_detector = self.mp_pose.Pose(
            static_image_mode=True,
            min_detection_confidence=0.5
        )
        self.mp_drawing = mp.solutions.drawing_utils
        self.gemini_generator = GeminiPlanGenerator()
    
    def preprocess_image(self, image_path):
        try:
            img_pil = Image.open(image_path)
            if img_pil.mode != 'RGB':
                img_pil = img_pil.convert('RGB')
            img_no_exif = Image.new(img_pil.mode, img_pil.size)
            img_no_exif.putdata(list(img_pil.getdata()))
            img_cv = cv2.cvtColor(np.array(img_no_exif), cv2.COLOR_RGB2BGR)
            return img_cv
        except Exception as e:
            logger.error(f"Image preprocessing error: {str(e)}")
            return None

    def detect_pose_landmarks(self, img_cv):
        try:
            img_rgb = cv2.cvtColor(img_cv, cv2.COLOR_BGR2RGB)
            results = self.pose_detector.process(img_rgb)
            if not results.pose_landmarks:
                return None, "No pose landmarks detected. Please use a clear, full-body image."
            return results.pose_landmarks.landmark, None
        except Exception as e:
            logger.error(f"Pose detection error: {str(e)}")
            return None, f"Pose detection failed: {str(e)}"
    
    def calculate_body_measurements(self, landmarks):
        try:
            left_shoulder = landmarks[self.mp_pose.PoseLandmark.LEFT_SHOULDER.value]
            right_shoulder = landmarks[self.mp_pose.PoseLandmark.RIGHT_SHOULDER.value]
            left_hip = landmarks[self.mp_pose.PoseLandmark.LEFT_HIP.value]
            right_hip = landmarks[self.mp_pose.PoseLandmark.RIGHT_HIP.value]
            nose = landmarks[self.mp_pose.PoseLandmark.NOSE.value]
            left_ankle = landmarks[self.mp_pose.PoseLandmark.LEFT_ANKLE.value]

            shoulder_width = abs(left_shoulder.x - right_shoulder.x)
            hip_width = abs(left_hip.x - right_hip.x)
            shoulder_depth = abs(left_shoulder.z - right_shoulder.z)
            hip_depth = abs(left_hip.z - right_hip.z)

            ratio_width = hip_width / shoulder_width if shoulder_width > 0 else 0
            ratio_depth = hip_depth / shoulder_depth if shoulder_depth > 0 else 0
            ratio_3d = (ratio_width + ratio_depth) / 2

            relative_height = abs(left_ankle.y - nose.y)

            return {
                'shoulder_width': round(shoulder_width, 4),
                'hip_width': round(hip_width, 4),
                'shoulder_depth': round(shoulder_depth, 4),
                'hip_depth': round(hip_depth, 4),
                'ratio_width': round(ratio_width, 3),
                'ratio_depth': round(ratio_depth, 3),
                'ratio_3d': round(ratio_3d, 3),
                'relative_height': round(relative_height, 4)
            }, None
        except Exception as e:
            logger.error(f"Body measurement calculation error: {str(e)}")
            return None, f"Failed to calculate measurements: {str(e)}"

    def classify_morphotype(self, ratio_3d, imc):
        if imc < 18.5:
            morphotype = 'Ectomorph'
            description = "Naturally lean, finds it hard to gain weight."
            characteristics = ["Lean body", "Fast metabolism", "Low body fat"]
        elif imc > 25:
            morphotype = 'Endomorph'
            description = "Tends to store fat, broader build."
            characteristics = ["Easily gains weight", "Broader frame", "Slower metabolism"]
        else:
            if ratio_3d > 0.65:
                morphotype = 'Endomorph'
                description = "Broader build, tends to store fat."
                characteristics = ["Broader build", "Stores fat easily"]
            elif ratio_3d < 0.45:
                morphotype = 'Ectomorph'
                description = "Slim build, hard to gain weight."
                characteristics = ["Slim build", "Hard to gain weight"]
            else:
                morphotype = 'Mesomorph'
                description = "Athletic, gains muscle easily."
                characteristics = ["Athletic", "Gains muscle easily"]

        return {
            'type': morphotype,
            'description': description,
            'characteristics': characteristics,
            'confidence': self.calculate_confidence(ratio_3d),
            'bmi': imc,
            'ratio_3d': ratio_3d
        }

    def calculate_confidence(self, ratio_3d):
        if ratio_3d < 0.35 or ratio_3d > 0.75:
            return "High"
        elif ratio_3d < 0.40 or ratio_3d > 0.70:
            return "Medium"
        else:
            return "Low"

    def estimate_body_stats(self, measurements, age=25, gender='unknown'):
        relative_height = measurements['relative_height']
        estimated_height_cm = relative_height * 170  # Simple scaling

        ratio_3d = measurements['ratio_3d']
        if ratio_3d < 0.45:
            estimated_bmi = 20
        elif ratio_3d > 0.65:
            estimated_bmi = 26
        else:
            estimated_bmi = 23

        estimated_weight_kg = estimated_bmi * ((estimated_height_cm / 100) ** 2)

        return {
            'height_cm': round(estimated_height_cm, 1),
            'weight_kg': round(estimated_weight_kg, 1),
            'estimated_bmi': round(estimated_bmi, 1)
        }

    def calculate_tdee(self, weight_kg, height_cm, age, gender, activity_level):
        if gender.lower() == 'male':
            bmr = 10 * weight_kg + 6.25 * height_cm - 5 * age + 5
        else:
            bmr = 10 * weight_kg + 6.25 * height_cm - 5 * age - 161

        activity_multipliers = {
            'sedentary': 1.2,
            'light': 1.375,
            'moderate': 1.55,
            'active': 1.725,
            'very_active': 1.9
        }

        multiplier = activity_multipliers.get(activity_level, 1.55)
        tdee = bmr * multiplier

        return {
            'bmr': round(bmr, 0),
            'tdee': round(tdee, 0),
            'activity_multiplier': multiplier
        }

    def analyze_image(self, image_path, age=25, gender='unknown', activity_level='moderate', goal='muscle_gain', preferences='', height=0, weight=0):
        try:
            img_cv = self.preprocess_image(image_path)
            if img_cv is None:
                return {'success': False, 'error': 'Failed to process image'}

            landmarks, error = self.detect_pose_landmarks(img_cv)
            if landmarks is None:
                return {'success': False, 'error': error}

            measurements, error = self.calculate_body_measurements(landmarks)
            if measurements is None:
                return {'success': False, 'error': error}

            # Estimate body stats if height/weight not provided
            if height > 0 and weight > 0:
                imc = weight / ((height / 100) ** 2)
                body_stats = {
                    'height_cm': height,
                    'weight_kg': weight,
                    'estimated_bmi': round(imc, 1)
                }
            else:
                body_stats = self.estimate_body_stats(measurements, age, gender)
                imc = body_stats['estimated_bmi']

            morphotype_info = self.classify_morphotype(measurements['ratio_3d'], imc)

            energy_info = self.calculate_tdee(
                body_stats['weight_kg'],
                body_stats['height_cm'],
                age,
                gender,
                activity_level
            )

            user_data = {
                'morphotype': morphotype_info['type'],
                'height': body_stats['height_cm'],
                'weight': body_stats['weight_kg'],
                'age': age,
                'gender': gender,
                'activity_level': activity_level,
                'goal': goal,
                'preferences': preferences,
                'tdee': energy_info['tdee']
            }

            ai_plans = self.gemini_generator.generate_personalized_plans(user_data)
            if not ai_plans.get('success', True):
                return {'success': False, 'error': ai_plans.get('error', 'Unknown Gemini error')}

            return {
                'success': True,
                'analysis': {
                    'morphotype': morphotype_info,
                    'measurements': measurements,
                    'body_stats': body_stats,
                    'energy': energy_info,
                    'workout_plan': ai_plans.get('workout_plan', {}),
                    'nutrition_plan': ai_plans.get('meal_plan', {}),
                    'additional_tips': ai_plans.get('additional_tips', []),
                    'user_info': {
                        'age': age,
                        'gender': gender,
                        'activity_level': activity_level,
                        'goal': goal,
                        'preferences': preferences,
                        'height': body_stats['height_cm'],
                        'weight': body_stats['weight_kg']
                    }
                }
            }

        except Exception as e:
            logger.exception("Error during image analysis")
            return {'success': False, 'error': f'Analysis failed: {str(e)}'}
