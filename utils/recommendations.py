
# ==================================================
# AGROVISION AI
# SMART CROP RECOMMENDATION SYSTEM
# ==================================================

# 1. CROP RECOMMENDATION FUNCTION

def recommend_crop(nitrogen, phosphorus, potassium, ph, rainfall):

    # Validate inputs
    if min(nitrogen, phosphorus, potassium, ph, rainfall) < 0:
        return "Invalid input values"

    # Validate pH
    if ph > 14:
        return "Invalid soil pH"

    # Validate soil nutrient values
    if nitrogen > 300 or phosphorus > 300 or potassium > 300:
        return "Invalid soil nutrient values"

    # Validate rainfall
    if rainfall > 5000:
        return "Invalid rainfall value"

    # Recommendation rules
    if 5.5 <= ph <= 7.0 and rainfall >= 100:
        return "Rice"

    elif ph >= 6.0 and nitrogen >= 40 and rainfall >= 50:
        return "Maize"

    elif ph >= 5.5 and rainfall >= 50 and potassium >= 20:
        return "Cotton"

    elif ph >= 5.0 and phosphorus >= 20:
        return "Pulses"

    elif rainfall < 50 and ph >= 5.5:
        return "Millets"

    else:
        return "Consult an agricultural expert"


# 2. CROP INFORMATION FUNCTION

def get_crop_info(crop):

    crop_details = {

        "Rice": {
            "description": "Rice is a major food crop that generally requires warm conditions and sufficient water.",
            "season": "Kharif",
            "water": "High water requirement",
            "soil": "Clayey or loamy soil"
        },

        "Maize": {
            "description": "Maize is an important cereal crop used for food and fodder.",
            "season": "Kharif and Rabi",
            "water": "Moderate water requirement",
            "soil": "Well-drained loamy soil"
        },

        "Cotton": {
            "description": "Cotton is an important commercial fibre crop.",
            "season": "Kharif",
            "water": "Moderate water requirement",
            "soil": "Well-drained soil"
        },

        "Pulses": {
            "description": "Pulses are protein-rich crops that can improve soil fertility.",
            "season": "Depends on variety",
            "water": "Low to moderate water requirement",
            "soil": "Well-drained soil"
        },

        "Millets": {
            "description": "Millets are hardy crops suitable for relatively dry conditions.",
            "season": "Mostly Kharif",
            "water": "Low water requirement",
            "soil": "Well-drained soil"
        }
    }

    return crop_details.get(crop, {
        "description": "No crop information available.",
        "season": "Not specified",
        "water": "Not specified",
        "soil": "Not specified"
    })


# 3. COMPLETE RECOMMENDATION DETAILS

def get_recommendation_details(
    nitrogen,
    phosphorus,
    potassium,
    ph,
    rainfall
):

    crop = recommend_crop(
        nitrogen,
        phosphorus,
        potassium,
        ph,
        rainfall
    )

    details = get_crop_info(crop)

    return {
        "crop": crop,
        "description": details["description"],
        "season": details["season"],
        "water": details["water"],
        "soil": details["soil"]
    }
