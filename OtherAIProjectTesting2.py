import os
import re
import numpy as np
import tensorflow as tf
from tensorflow.keras.applications.mobilenet_v2 import preprocess_input
from tensorflow.keras.utils import load_img, img_to_array

# ═══════════════════════════════════════════════════════════════
# 1. EXACT DATASET CLASS NAMES (38 Classes)
# ═══════════════════════════════════════════════════════════════
CLASS_NAMES = [
    "Apple___Apple_scab", "Apple___Black_rot", "Apple___Cedar_apple_rust", "Apple___healthy",
    "Blueberry___healthy", "Cherry_(including_sour)___Powdery_mildew", "Cherry_(including_sour)___healthy",
    "Corn_(maize)___Cercospora_leaf_spot Gray_leaf_spot", "Corn_(maize)___Common_rust_",
    "Corn_(maize)___Northern_Leaf_Blight", "Corn_(maize)___healthy", "Grape___Black_rot",
    "Grape___Esca_(Black_Measles)", "Grape___Leaf_blight_(Isariopsis_Leaf_Spot)", "Grape___healthy",
    "Orange___Haunglongbing_(Citrus_greening)", "Peach___Bacterial_spot", "Peach___healthy",
    "Pepper,_bell___Bacterial_spot", "Pepper,_bell___healthy", "Potato___Early_blight",
    "Potato___Late_blight", "Potato___healthy", "Raspberry___healthy", "Soybean___healthy",
    "Squash___Powdery_mildew", "Strawberry___Leaf_scorch", "Strawberry___healthy",
    "Tomato___Bacterial_spot", "Tomato___Early_blight", "Tomato___Late_blight", "Tomato___Leaf_Mold",
    "Tomato___Septoria_leaf_spot", "Tomato___Spider_mites Two-spotted_spider_mite",
    "Tomato___Target_Spot", "Tomato___Tomato_Yellow_Leaf_Curl_Virus", "Tomato___Tomato_mosaic_virus",
    "Tomato___healthy"
]

# ═══════════════════════════════════════════════════════════════
# 2. UNIFIED KNOWLEDGE BASE
# ═══════════════════════════════════════════════════════════════
KNOWLEDGE_BASE = {
    "apple": {
        "taxonomy": {"kingdom": "Plantae", "phylum": "Tracheophyta", "class": "Magnoliopsida", "order": "Rosales", "family": "Rosaceae", "genus": "Malus", "species": "M. domestica"},
        "morphology": {"habit": "Deciduous tree (3-12m)", "leaves": "Oval, serrated margins, alternate", "flowers": "5-petaled white/pink clusters", "fruits": "Pome, 5-10cm, red/green/yellow"},
        "agri": {"difficulty": "Intermediate", "water": "25-30L/week", "npk": "10-10-10 + calcium", "sunlight": "6-8 hrs full sun", "climate": "15-25°C, requires chill hours", "timeline": "2-5 years to harvest"},
        "edibility_healthy": {"safe": ["flesh", "skin"], "unsafe": ["seeds", "stems", "leaves"], "note": "Flesh safe. Seeds contain trace amygdalin (harmless unless chewed in large quantities)."},
        "edibility_diseased": {"safe": ["flesh (if leaf-only disease)"], "unsafe": ["fruit with active lesions", "mummified fruit"], "note": "Do not eat fruit with active fungal lesions. Remove affected parts."},
        "diseases": {
            "apple_scab": {"cause": "Fungus (Venturia inaequalis)", "severity": "Moderate", "treatment": ["Remove fallen leaves", "Spring fungicide/copper spray", "Plant resistant cultivars"], "prevention": ["Improve canopy airflow", "Avoid overhead watering", "Sanitize orchard floor"], "recovery": "New leaves emerge clean. No new lesions after 14 days.", "disposal": "🔥 Burn or solarize. Spores overwinter in leaf litter."},
            "black_rot": {"cause": "Fungus (Botryosphaeria spp.)", "severity": "High", "treatment": ["Prune infected wood", "Copper fungicides", "Remove mummified fruit"], "prevention": ["Sterilize pruning tools", "Avoid fruit wounds", "Late dormant spray"], "recovery": "Lesions stop expanding. Bark calluses over.", "disposal": "🔥 Burn infected wood. Do not compost."},
            "cedar_apple_rust": {"cause": "Fungus (Gymnosporangium juniperi-virginianae)", "severity": "Moderate", "treatment": ["Early spring fungicide", "Remove nearby junipers if feasible"], "prevention": ["Plant resistant varieties", "Monitor alternate hosts"], "recovery": "Yellow spots fade. No new tube structures on undersides.", "disposal": "♻️ Standard compost acceptable."}
        }
    },
    "blueberry": {
        "taxonomy": {"kingdom": "Plantae", "phylum": "Tracheophyta", "class": "Magnoliopsida", "order": "Ericales", "family": "Ericaceae", "genus": "Vaccinium", "species": "V. corymbosum"},
        "morphology": {"habit": "Deciduous shrub (1.5-4m)", "leaves": "Oval, leathery, turn red in fall", "flowers": "Bell-shaped white/pink", "fruits": "Small drupes, 5-16mm, blue-purple"},
        "agri": {"difficulty": "Intermediate (needs acidic soil)", "water": "20-25L/week", "npk": "Low N, acidify soil (pH 4.5-5.5)", "sunlight": "6-8 hrs full sun", "climate": "15-28°C, requires dormancy", "timeline": "2-3 years to fruit"},
        "edibility_healthy": {"safe": ["berries", "leaves"], "unsafe": [], "note": "Completely safe. Leaves make excellent antioxidant tea."},
        "edibility_diseased": {"safe": ["berries (if leaf-only)"], "unsafe": ["mouldy berries"], "note": "Only discard berries with visible mould or soft rot."},
        "diseases": {"healthy": {"cause": "N/A", "severity": "Low", "treatment": ["None needed"], "prevention": ["Maintain soil acidity", "Prune for airflow", "Mulch heavily"], "recovery": "N/A", "disposal": "♻️ All plant matter composts safely."}}
    },
    "cherry": {
        "taxonomy": {"kingdom": "Plantae", "phylum": "Tracheophyta", "class": "Magnoliopsida", "order": "Rosales", "family": "Rosaceae", "genus": "Prunus", "species": "P. avium / P. cerasus"},
        "morphology": {"habit": "Deciduous tree (4-12m)", "leaves": "Oval, serrated, glossy green", "flowers": "5-petaled white clusters", "fruits": "Drupe, 1-2cm, red/black"},
        "agri": {"difficulty": "Advanced", "water": "30-40L/week during fruit set", "npk": "Balanced 10-10-10", "sunlight": "6-8 hrs full sun", "climate": "15-25°C, avoid late frosts", "timeline": "3-5 years to fruit"},
        "edibility_healthy": {"safe": ["fruit flesh"], "unsafe": ["pits", "leaves", "stems"], "note": "Flesh safe. Pits contain amygdalin — toxic if cracked. Toxic to pets."},
        "edibility_diseased": {"safe": ["symptom-free fruit"], "unsafe": ["fruit with powdery mildew coating", "cracked/rotting fruit"], "note": "Wash thoroughly. Do not eat fruit with active fungal coating."},
        "diseases": {"powdery_mildew": {"cause": "Fungi (Erysiphales)", "severity": "Moderate", "treatment": ["Neem oil", "Sulfur spray", "Baking soda mix"], "prevention": ["Space trees", "Prune for airflow", "Water at base"], "recovery": "White coating disappears. Leaves regain green color.", "disposal": "♻️ Compost safe. Fungus breaks down in heat."}}
    },
    "corn": {
        "taxonomy": {"kingdom": "Plantae", "phylum": "Tracheophyta", "class": "Liliopsida", "order": "Poales", "family": "Poaceae", "genus": "Zea", "species": "Z. mays"},
        "morphology": {"habit": "Annual grass (2-4m)", "leaves": "Long, broad, parallel veins", "flowers": "Male tassels (top), female silks (ears)", "fruits": "Caryopsis (kernels) on cob"},
        "agri": {"difficulty": "Beginner-Friendly", "water": "30-40L/week", "npk": "High N early, balanced later", "sunlight": "8-10 hrs full sun", "climate": "20-30°C, frost-sensitive", "timeline": "60-100 days to harvest"},
        "edibility_healthy": {"safe": ["kernels", "silk", "young cobs"], "unsafe": [], "note": "Completely safe. Silk can be used for medicinal tea."},
        "edibility_diseased": {"safe": ["kernels (if leaf-only)"], "unsafe": ["ears with visible mould/mycotoxins"], "note": "Never eat mouldy corn. Mycotoxins survive cooking."},
        "diseases": {
            "cercospora_leaf_spot": {"cause": "Fungus (Cercospora zeae-maydis)", "severity": "High", "treatment": ["Foliar fungicides", "Crop rotation", "Resistant hybrids"], "prevention": ["Till under debris", "Avoid continuous corn", "Balanced fertility"], "recovery": "Lesions dry/turn gray. No new rectangular spots.", "disposal": "🔥 Burn or deep bury. Spores survive in residue."},
            "common_rust": {"cause": "Fungus (Puccinia sorghi)", "severity": "Low", "treatment": ["Usually none needed", "Fungicide if severe"], "prevention": ["Early planting", "Resistant hybrids"], "recovery": "Pustules turn brown/dry. Leaves remain functional.", "disposal": "♻️ Compost safe."},
            "northern_leaf_blight": {"cause": "Fungus (Exserohilum turcicum)", "severity": "High", "treatment": ["Foliar fungicides", "Crop rotation"], "prevention": ["Resistant hybrids", "Till under debris", "Avoid overhead irrigation"], "recovery": "Elliptical lesions stop expanding.", "disposal": "🗑️ Remove from field. Do not compost."}
        }
    },
    "grape": {
        "taxonomy": {"kingdom": "Plantae", "phylum": "Tracheophyta", "class": "Magnoliopsida", "order": "Vitales", "family": "Vitaceae", "genus": "Vitis", "species": "V. vinifera"},
        "morphology": {"habit": "Deciduous woody vine", "leaves": "Palmate, 3-5 lobes, serrated", "flowers": "Tiny yellow-green clusters", "fruits": "Berries in clusters"},
        "agri": {"difficulty": "Advanced", "water": "25-35L/week, reduce near harvest", "npk": "Low N, high K for fruit", "sunlight": "7-9 hrs full sun", "climate": "15-30°C, sensitive to humidity", "timeline": "3 years to first harvest"},
        "edibility_healthy": {"safe": ["fruit", "leaves", "seeds"], "unsafe": [], "note": "Safe for humans. DEADLY TO DOGS/CATS."},
        "edibility_diseased": {"safe": ["fruit (if leaf-only)"], "unsafe": ["berries with black measles spots", "mouldy clusters"], "note": "Do not eat berries showing black lesions or soft rot."},
        "diseases": {
            "black_rot": {"cause": "Fungus (Guignardia bidwellii)", "severity": "High", "treatment": ["Remove mummified fruit", "Copper fungicides", "Prune infected canes"], "prevention": ["Improve airflow", "Avoid fruit wounds", "Sanitize tools"], "recovery": "Lesions stop spreading. New fruit sets normally.", "disposal": "🔥 Burn mummified fruit."},
            "esca": {"cause": "Complex wood fungi", "severity": "Critical", "treatment": ["No cure. Remove infected vines"], "prevention": ["Protect pruning wounds", "Avoid vine stress", "Use certified stock"], "recovery": "Not recoverable.", "disposal": "🔥 Burn all infected wood."},
            "leaf_blight": {"cause": "Fungi/Bacteria (Isariopsis)", "severity": "Moderate", "treatment": ["Remove infected leaves", "Copper/bactericide sprays"], "prevention": ["Improve drainage", "Space canes", "Avoid leaf wetness"], "recovery": "Brown areas dry out. No new halos.", "disposal": "♻️ Compost acceptable if hot (>60°C)."}
        }
    },
    "orange": {
        "taxonomy": {"kingdom": "Plantae", "phylum": "Tracheophyta", "class": "Magnoliopsida", "order": "Sapindales", "family": "Rutaceae", "genus": "Citrus", "species": "C. sinensis"},
        "morphology": {"habit": "Evergreen tree (3-10m)", "leaves": "Glossy, oval, aromatic", "flowers": "5-petaled waxy white", "fruits": "Hesperidium, 6-10cm, orange"},
        "agri": {"difficulty": "Intermediate", "water": "30-40L/week", "npk": "Citrus-specific (high N, +Mg/Zn/Fe)", "sunlight": "8-10 hrs full sun", "climate": "20-32°C, frost kills fruit", "timeline": "3-5 years to fruit"},
        "edibility_healthy": {"safe": ["flesh", "juice", "zest", "peel"], "unsafe": [], "note": "Completely safe. Rich in Vitamin C."},
        "edibility_diseased": {"safe": ["flesh (if peel intact)"], "unsafe": ["fruit with greening symptoms", "mouldy peel"], "note": "Greening makes fruit bitter but not toxic. Discard if mouldy."},
        "diseases": {"huanglongbing": {"cause": "Bacteria (Candidatus Liberibacter)", "severity": "Critical", "treatment": ["No cure. Remove tree immediately"], "prevention": ["Control Asian citrus psyllid", "Plant certified trees", "Quarantine"], "recovery": "Not recoverable.", "disposal": "🗑️ Bag and trash. Report to agricultural authority."}}
    },
    "peach": {
        "taxonomy": {"kingdom": "Plantae", "phylum": "Tracheophyta", "class": "Magnoliopsida", "order": "Rosales", "family": "Rosaceae", "genus": "Prunus", "species": "P. persica"},
        "morphology": {"habit": "Deciduous tree (3-8m)", "leaves": "Lanceolate, finely serrated", "flowers": "5-petaled pink", "fruits": "Drupe, 7-10cm, fuzzy skin"},
        "agri": {"difficulty": "Advanced", "water": "25-35L/week", "npk": "Balanced 10-10-10 + K", "sunlight": "7-9 hrs full sun", "climate": "15-28°C, needs chill hours", "timeline": "2-4 years to fruit"},
        "edibility_healthy": {"safe": ["fruit flesh", "skin"], "unsafe": ["pit kernel", "leaves", "bark"], "note": "Flesh safe. Pit kernel toxic. Leaves toxic to horses."},
        "edibility_diseased": {"safe": ["symptom-free fruit"], "unsafe": ["fruit with bacterial ooze", "mummified fruit"], "note": "Wash thoroughly. Do not eat fruit with active lesions."},
        "diseases": {"bacterial_spot": {"cause": "Bacteria (Xanthomonas spp.)", "severity": "High", "treatment": ["Copper sprays", "Remove infected plants", "Bactericides"], "prevention": ["Use clean stock", "Avoid overhead watering", "Crop rotation"], "recovery": "Spots stop forming. Leaves regain uniform color.", "disposal": "🗑️ Bag and trash. Bacteria spreads in water."}}
    },
    "pepper": {
        "taxonomy": {"kingdom": "Plantae", "phylum": "Tracheophyta", "class": "Magnoliopsida", "order": "Solanales", "family": "Solanaceae", "genus": "Capsicum", "species": "C. annuum"},
        "morphology": {"habit": "Annual herbaceous shrub", "leaves": "Oval, smooth, alternate", "flowers": "Small white 5-petaled", "fruits": "Blocky 3-4 lobed berry"},
        "agri": {"difficulty": "Beginner-Friendly", "water": "20-30L/week", "npk": "Balanced 10-10-10 + Ca", "sunlight": "6-8 hrs full sun", "climate": "20-30°C, frost kills", "timeline": "60-90 days to harvest"},
        "edibility_healthy": {"safe": ["fruit", "seeds"], "unsafe": ["leaves", "stems"], "note": "Fruit safe. Leaves/stems mildly toxic (nightshade family)."},
        "edibility_diseased": {"safe": ["firm fruit (if leaf-only)"], "unsafe": ["fruit with bacterial lesions", "soft rot"], "note": "Do not eat fruit with active lesions or mushy spots."},
        "diseases": {"bacterial_spot": {"cause": "Bacteria (Xanthomonas spp.)", "severity": "High", "treatment": ["Copper sprays", "Remove infected plants", "Bactericides"], "prevention": ["Use disease-free seeds", "Avoid overhead watering", "Crop rotation"], "recovery": "Spots stop forming. Leaves regain uniform color.", "disposal": "🗑️ Bag and trash. Bacteria spreads easily."}}
    },
    "potato": {
        "taxonomy": {"kingdom": "Plantae", "phylum": "Tracheophyta", "class": "Magnoliopsida", "order": "Solanales", "family": "Solanaceae", "genus": "Solanum", "species": "S. tuberosum"},
        "morphology": {"habit": "Annual herbaceous", "leaves": "Pinnate, dark green, hairy", "flowers": "5-pointed star white/purple", "fruits": "Toxic green berries, edible tubers"},
        "agri": {"difficulty": "Beginner-Friendly", "water": "25-35L/week", "npk": "Low N, high P/K", "sunlight": "6-8 hrs full sun", "climate": "15-20°C optimal", "timeline": "70-120 days to harvest"},
        "edibility_healthy": {"safe": ["mature tuber flesh (cooked)"], "unsafe": ["green skin", "sprouts", "leaves", "stems", "berries"], "note": "Cooked tubers safe. GREEN/SPOUTED contain solanine — DO NOT EAT."},
        "edibility_diseased": {"safe": ["tubers without lesions"], "unsafe": ["tubers with late blight rot", "soft rot"], "note": "Do not eat tubers with water-soaked lesions or foul smell."},
        "diseases": {
            "early_blight": {"cause": "Fungus (Alternaria solani)", "severity": "Moderate", "treatment": ["Fungicides", "Remove lower leaves", "Mulch heavily"], "prevention": ["Crop rotation", "Stake plants", "Water at soil level"], "recovery": "Target spots dry/fall off. New growth clean.", "disposal": "🔥 Burn or deep bury."},
            "late_blight": {"cause": "Oomycete (Phytophthora infestans)", "severity": "Critical", "treatment": ["Apply fungicide immediately", "Destroy infected plants"], "prevention": ["Resistant varieties", "Destroy volunteers", "Avoid wet foliage"], "recovery": "Lesions dry. No white sporulation.", "disposal": "🔥 Burn immediately. Spreads rapidly."}
        }
    },
    "raspberry": {
        "taxonomy": {"kingdom": "Plantae", "phylum": "Tracheophyta", "class": "Magnoliopsida", "order": "Rosales", "family": "Rosaceae", "genus": "Rubus", "species": "R. idaeus"},
        "morphology": {"habit": "Biennial cane shrub", "leaves": "Compound, 3-5 leaflets", "flowers": "Small white 5-petaled", "fruits": "Aggregate drupe, hollow core"},
        "agri": {"difficulty": "Intermediate", "water": "25-30L/week", "npk": "Balanced 10-10-10 + Mg", "sunlight": "6-8 hrs full sun", "climate": "15-25°C", "timeline": "2nd year fruits"},
        "edibility_healthy": {"safe": ["berries", "leaves"], "unsafe": [], "note": "Completely safe. Leaves used medicinally."},
        "edibility_diseased": {"safe": ["clean berries"], "unsafe": ["mouldy berries"], "note": "Wash thoroughly. Discard berries with mould."},
        "diseases": {"healthy": {"cause": "N/A", "severity": "Low", "treatment": ["None"], "prevention": ["Prune old canes", "Mulch", "Ensure airflow"], "recovery": "N/A", "disposal": "♻️ All plant matter composts safely."}}
    },
    "soybean": {
        "taxonomy": {"kingdom": "Plantae", "phylum": "Tracheophyta", "class": "Magnoliopsida", "order": "Fabales", "family": "Fabaceae", "genus": "Glycine", "species": "G. max"},
        "morphology": {"habit": "Annual bush/vine", "leaves": "Trifoliate, hairy", "flowers": "Small white/purple pea-like", "fruits": "Hairy pod with beans"},
        "agri": {"difficulty": "Intermediate", "water": "20-30L/week", "npk": "Low N (fixes own), high P/K", "sunlight": "6-8 hrs full sun", "climate": "20-30°C", "timeline": "80-120 days"},
        "edibility_healthy": {"safe": ["cooked beans", "tofu", "soy milk"], "unsafe": ["raw beans"], "note": "Must be cooked. Raw contains trypsin inhibitors."},
        "edibility_diseased": {"safe": ["healthy pods"], "unsafe": ["pods with mould/mycotoxins"], "note": "Cook thoroughly. Discard mouldy pods."},
        "diseases": {"healthy": {"cause": "N/A", "severity": "Low", "treatment": ["None"], "prevention": ["Rotate with non-legumes", "Inoculate rhizobia", "Weed control"], "recovery": "N/A", "disposal": "♻️ Compost safe."}}
    },
    "squash": {
        "taxonomy": {"kingdom": "Plantae", "phylum": "Tracheophyta", "class": "Magnoliopsida", "order": "Cucurbitales", "family": "Cucurbitaceae", "genus": "Cucurbita", "species": "C. pepo / C. maxima"},
        "morphology": {"habit": "Annual trailing vine", "leaves": "Large, lobed, hairy", "flowers": "Large yellow-orange trumpet", "fruits": "Large fleshy fruit with hard rind"},
        "agri": {"difficulty": "Beginner-Friendly", "water": "30-40L/week", "npk": "Balanced 10-10-10 + P", "sunlight": "8-10 hrs full sun", "climate": "20-30°C", "timeline": "50-100 days"},
        "edibility_healthy": {"safe": ["flesh", "seeds", "flowers", "leaves"], "unsafe": ["bitter specimens"], "note": "If VERY BITTER, do not eat (cucurbitacins)."},
        "edibility_diseased": {"safe": ["firm flesh (if leaf-only)"], "unsafe": ["rotting fruit", "mouldy flesh"], "note": "Cut away affected areas. Do not eat soft flesh."},
        "diseases": {"powdery_mildew": {"cause": "Fungi (Podosphaera/Erysiphe)", "severity": "Moderate", "treatment": ["Neem oil", "Sulfur spray", "Baking soda mix"], "prevention": ["Space plants", "Water at base", "Prune for airflow"], "recovery": "White coating disappears.", "disposal": "♻️ Compost safe."}}
    },
    "strawberry": {
        "taxonomy": {"kingdom": "Plantae", "phylum": "Tracheophyta", "class": "Magnoliopsida", "order": "Rosales", "family": "Rosaceae", "genus": "Fragaria", "species": "F. ananassa"},
        "morphology": {"habit": "Low-growing perennial", "leaves": "Trifoliate, serrated", "flowers": "5-petaled white, yellow center", "fruits": "Accessory fruit, red, conical"},
        "agri": {"difficulty": "Beginner-Friendly", "water": "20-30L/week", "npk": "Balanced 10-10-10 + K", "sunlight": "6-8 hrs full sun", "climate": "15-25°C", "timeline": "Harvests in 2nd season"},
        "edibility_healthy": {"safe": ["fruit", "leaves"], "unsafe": [], "note": "Completely safe. Leaves make excellent tea."},
        "edibility_diseased": {"safe": ["firm berries"], "unsafe": ["berries with mould", "soft spots"], "note": "Wash thoroughly. Discard mouldy berries."},
        "diseases": {"leaf_scorch": {"cause": "Fungus (Diplocarpon earlianum) or stress", "severity": "Moderate", "treatment": ["Fungicides", "Remove infected leaves", "Adequate watering"], "prevention": ["Good air circulation", "Avoid water stress", "Mulching"], "recovery": "Leaf edges stop browning.", "disposal": "♻️ Compost acceptable if hot."}}
    },
    "tomato": {
        "taxonomy": {"kingdom": "Plantae", "phylum": "Tracheophyta", "class": "Magnoliopsida", "order": "Solanales", "family": "Solanaceae", "genus": "Solanum", "species": "S. lycopersicum"},
        "morphology": {"habit": "Annual/Perennial vine", "leaves": "Pinnate, hairy, aromatic", "flowers": "Small yellow star-shaped", "fruits": "True berry, round/elongated"},
        "agri": {"difficulty": "Beginner-Intermediate", "water": "25-35L/week, consistent", "npk": "Low N early, high P/K for fruit", "sunlight": "8-10 hrs full sun", "climate": "20-30°C", "timeline": "60-100 days"},
        "edibility_healthy": {"safe": ["ripe fruit"], "unsafe": ["leaves", "stems", "flowers", "green fruit (large amounts)"], "note": "Ripe fruits safe. Leaves/stems contain tomatine — TOXIC."},
        "edibility_diseased": {"safe": ["fruit without lesions (if leaf-only)"], "unsafe": ["fruit with blight lesions", "mouldy fruit"], "note": "Do not eat fruit with water-soaked spots or fuzzy mould."},
        "diseases": {
            "bacterial_spot": {"cause": "Bacteria (Xanthomonas spp.)", "severity": "High", "treatment": ["Copper sprays", "Remove infected plants", "Bactericides"], "prevention": ["Disease-free seeds", "Avoid overhead watering", "Crop rotation"], "recovery": "Spots stop forming.", "disposal": "🗑️ Bag and trash."},
            "early_blight": {"cause": "Fungus (Alternaria solani)", "severity": "Moderate", "treatment": ["Fungicides", "Remove infected leaves", "Mulching"], "prevention": ["Crop rotation", "Adequate spacing", "Water at base"], "recovery": "Target spots dry/fall off.", "disposal": "🔥 Burn or deep bury."},
            "late_blight": {"cause": "Oomycete (Phytophthora infestans)", "severity": "Critical", "treatment": ["Fungicides immediately", "Remove and destroy plants"], "prevention": ["Resistant varieties", "Good airflow", "Avoid overhead watering"], "recovery": "Lesions dry. No white sporulation.", "disposal": "🔥 Burn immediately."},
            "leaf_mold": {"cause": "Fungus (Passalora fulva)", "severity": "Moderate", "treatment": ["Improve ventilation", "Fungicides", "Remove infected leaves"], "prevention": ["Lower humidity", "Increase airflow", "Resistant cultivars"], "recovery": "Velvety growth disappears.", "disposal": "♻️ Compost safe if hot."},
            "septoria_leaf_spot": {"cause": "Fungus (Septoria lycopersici)", "severity": "Moderate", "treatment": ["Fungicides", "Remove infected leaves", "Mulching"], "prevention": ["Crop rotation", "Avoid overhead water", "Stake for airflow"], "recovery": "Small spots with black dots stop appearing.", "disposal": "🔥 Burn or deep bury."},
            "spider_mites": {"cause": "Arachnids (Tetranychus urticae)", "severity": "Moderate", "treatment": ["Water blast", "Insecticidal soap", "Neem oil", "Predatory mites"], "prevention": ["Keep hydrated", "Avoid dust", "Monitor undersides"], "recovery": "Stippling stops. Webbing disappears.", "disposal": "♻️ Compost safe if hot."},
            "target_spot": {"cause": "Fungus (Corynespora cassiicola)", "severity": "Moderate", "treatment": ["Fungicides", "Remove infected leaves"], "prevention": ["Crop rotation", "Good airflow", "Avoid leaf wetness"], "recovery": "Concentric ring lesions dry out.", "disposal": "🔥 Burn or deep bury."},
            "yellow_leaf_curl_virus": {"cause": "Virus (Whitefly-transmitted)", "severity": "Critical", "treatment": ["No cure. Remove plant", "Control whiteflies"], "prevention": ["Reflective mulch", "Resistant varieties", "Insect netting"], "recovery": "Not recoverable.", "disposal": "🗑️ Remove entire plant. Sterilize tools."},
            "mosaic_virus": {"cause": "Virus (Tobamovirus)", "severity": "High", "treatment": ["No cure. Remove plant", "Sanitize tools"], "prevention": ["Virus-free seed", "Hand washing", "Control aphids"], "recovery": "Not recoverable.", "disposal": "🗑️ Remove entire plant. Sterilize tools."}
        }
    }
}

# ═══════════════════════════════════════════════════════════════
# 3. HELPER FUNCTIONS
# ═══════════════════════════════════════════════════════════════
def normalize_label(label):
    """Converts 'Tomato___Early_blight' → ('tomato', 'early blight')"""
    if "___" in label:
        plant, disease = label.split("___", 1)
    else:
        plant, disease = label, "healthy"
    
    plant_clean = plant.replace("_", " ").replace(",", "").strip().lower()
    plant_clean = re.sub(r'\(.*?\)', '', plant_clean).strip()
    disease_clean = disease.replace("_", " ").strip().lower()
    return plant_clean, disease_clean

def lookup_knowledge(plant_name, disease_name):
    """Robust mapping from normalized dataset labels to KB keys"""
    plant_norm = plant_name.lower().replace(" ", "_")
    disease_norm = disease_name.lower().replace(" ", "_").replace("-", "_")
    
    # Find plant
    plant_key = next((k for k in KNOWLEDGE_BASE if k in plant_norm), None)
    if not plant_key:
        return None, "healthy", {}, {}
        
    diseases = KNOWLEDGE_BASE[plant_key].get("diseases", {})
    disease_key = "healthy"
    
    # Exact match
    if disease_norm in diseases:
        disease_key = disease_norm
    else:
        # Substring fallback (handles 'late blight' -> 'late_blight', etc.)
        for k in diseases:
            if k in disease_norm:
                disease_key = k
                break
                
    return plant_key, disease_key, KNOWLEDGE_BASE[plant_key], diseases.get(disease_key, {})

# ═══════════════════════════════════════════════════════════════
# 4. CORE INFERENCE ENGINE
# ═══════════════════════════════════════════════════════════════
def predict_plant(image_path, model, confidence_threshold=0.65, top_k=3):
    img = load_img(image_path, target_size=(150, 150)) # Adjust to (224, 224) if using standard MobileNetV2
    img_array = img_to_array(img)
    img_array = np.expand_dims(img_array, axis=0)
    
    predictions = model.predict(img_array, verbose=0)[0]
    top_indices = np.argsort(predictions)[::-1][:top_k]
    
    winner_idx = top_indices[0]
    winner_label = CLASS_NAMES[winner_idx]
    winner_conf = float(predictions[winner_idx])
    
    plant_name, disease_name = normalize_label(winner_label)
    is_healthy = "healthy" in disease_name
    out_of_scope = winner_conf < confidence_threshold
    
    plant_key, disease_key, plant_data, disease_data = lookup_knowledge(plant_name, disease_name)
    
    result = {
        "prediction": {
            "raw_label": winner_label,
            "plant": plant_name.title(),
            "disease": "None" if is_healthy else disease_name.replace("_", " ").title(),
            "is_healthy": is_healthy,
            "confidence": winner_conf,
            "confidence_percent": f"{winner_conf*100:.1f}%",
            "out_of_scope": out_of_scope
        },
        "top_predictions": [{"label": CLASS_NAMES[i], "confidence": float(predictions[i])} for i in top_indices],
        "taxonomy": plant_data.get("taxonomy", {}),
        "morphology": plant_data.get("morphology", {}),
        "agricultural_planning": plant_data.get("agri", {}),
        "edibility": {
            "healthy_state": plant_data.get("edibility_healthy", {}),
            "diseased_state": plant_data.get("edibility_diseased", {}),
            "current_state": "healthy" if is_healthy else "diseased"
        },
        "diagnostics": disease_data if not is_healthy else {
            "cause": "N/A",
            "severity": "Low",
            "treatment": ["Maintain optimal growing conditions"],
            "prevention": ["Continue current care routine", "Monitor regularly"],
            "recovery": "Plant is healthy. No action required.",
            "disposal": "N/A"
        },
        "safety_logistics": {
            "disposal_guideline": disease_data.get("disposal", "♻️ Standard composting acceptable."),
            "safe_to_harvest": is_healthy or (disease_key not in ["late_blight", "yellow_leaf_curl_virus", "mosaic_virus", "huanglongbing"])
        }
    }
    return result

# ═══════════════════════════════════════════════════════════════
# 5. CONSOLE PRETTY PRINTER
# ═══════════════════════════════════════════════════════════════
def print_report(result):
    p = result["prediction"]
    t = result["taxonomy"]
    m = result["morphology"]
    a = result["agricultural_planning"]
    e = result["edibility"]
    d = result["diagnostics"]
    s = result["safety_logistics"]
    
    severity_map = {"Low": "🟢 Low", "Moderate": "🟡 Moderate", "High": "🟠 High", "Critical": "🔴 Critical"}
    severity_display = severity_map.get(d.get("severity", ""), f"⚪ {d.get('severity', 'Unknown')}")
    
    print("\n" + "═" * 70)
    print(" 🌿 PLANT DIAGNOSTICS & MANAGEMENT REPORT")
    print("═" * 70)
    
    if p["out_of_scope"]:
        print(f"\n⚠️  LOW CONFIDENCE ({p['confidence_percent']})")
        print("   Model uncertain. This plant may be out of dataset scope.")
        print("   ➤ Consult local agronomist before applying treatments.")
    else:
        print(f"\n✅ CONFIDENCE: {p['confidence_percent']}")
        
    print(f"\n🌱 PLANT    : {p['plant']}")
    print(f"🔬 TAXONOMY : {t.get('kingdom','?')} > {t.get('phylum','?')} > {t.get('class','?')} > {t.get('order','?')} > {t.get('family','?')} > {t.get('genus','?')} > {t.get('species','?')}")
    print(f"📊 STATUS   : {'✅ HEALTHY' if p['is_healthy'] else '🦠 ' + p['disease']}")
    
    print(f"\n🍃 MORPHOLOGY:")
    print(f"   • Habit  : {m.get('habit','N/A')}")
    print(f"   • Leaves : {m.get('leaves','N/A')}")
    print(f"   • Flowers: {m.get('flowers','N/A')}")
    print(f"   • Fruits : {m.get('fruits','N/A')}")
    
    print(f"\n📅 AGRICULTURAL PLANNING:")
    print(f"   • Difficulty : {a.get('difficulty','N/A')}")
    print(f"   • Water      : {a.get('water','N/A')}")
    print(f"   • NPK        : {a.get('npk','N/A')}")
    print(f"   • Sunlight   : {a.get('sunlight','N/A')}")
    print(f"   • Climate    : {a.get('climate','N/A')}")
    print(f"   • Timeline   : {a.get('timeline','N/A')}")
    
    current_ed = e["healthy_state"] if e["current_state"] == "healthy" else e["diseased_state"]
    print(f"\n🍎 EDIBILITY ({e['current_state'].upper()} STATE):")
    print(f"   • Safe Parts : {', '.join(current_ed.get('safe', [])) or 'None listed'}")
    print(f"   • Toxic Parts: {', '.join(current_ed.get('unsafe', [])) or 'None listed'}")
    print(f"   • Note       : {current_ed.get('note', 'No specific warnings.')}")
    
    if not p["is_healthy"]:
        print(f"\n🔍 DIAGNOSIS & TREATMENT:")
        print(f"   • Cause    : {d.get('cause', 'Unknown')}")
        print(f"   • Severity : {severity_display}")
        print(f"\n   💊 TREATMENT:")
        for item in d.get("treatment", []): print(f"      • {item}")
        print(f"\n   🛡️ PREVENTION:")
        for item in d.get("prevention", []): print(f"      • {item}")
        print(f"\n   📈 RECOVERY CHECKLIST:")
        print(f"      • {d.get('recovery', 'Monitor 14 days. No new symptoms = recovering.')}")
        
    print(f"\n🗑️ DISPOSAL & BIOSECURITY:")
    print(f"   {s.get('disposal_guideline', '♻️ Standard composting acceptable.')}")
    print(f"   • Harvest Safe? {'✅ Yes (fruit unaffected)' if s['safe_to_harvest'] else '🛑 Delay harvest / inspect closely'}")
    
    print("\n" + "═" * 70)

# ═══════════════════════════════════════════════════════════════
# 6. MODEL LOADER & MAIN EXECUTION
# ═══════════════════════════════════════════════════════════════
def load_model_safe(model_path):
    return tf.keras.models.load_model(model_path, custom_objects={'preprocess_input': preprocess_input})

def analyze(image_path, model_path="final_semester_plant_model.keras"):
    if not os.path.exists(model_path):
        raise FileNotFoundError(f"Model not found: {model_path}")
        
    model = load_model_safe(model_path)
    result = predict_plant(image_path, model)
    print_report(result)
    return result

if __name__ == "__main__":
    test_image = ").png" 
    if os.path.exists(test_image):
        analyze(test_image)
    else:
        print("⚠️ Place a test image named 'test_leaf.jpg' in this folder and run again.")