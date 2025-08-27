from flask import Flask, jsonify, request
import pickle
import pandas as pd
from train_model import InventoryRecommendationSystem
import mysql.connector
import traceback
import logging

# Configure logging
logging.basicConfig(level=logging.DEBUG)
logger = logging.getLogger(__name__)

app = Flask(__name__)

# Cấu hình database
DB_CONFIG = {
    'host': "baro1293.mysql.pythonanywhere-services.com",
    'user': "baro1293",
    'password': "03092112Dd!?!",
    'database': "baro1293$restaurant"  # Note: No backslash here
}

def load_model():
    """Tải mô hình đã huấn luyện"""
    try:
        with open('models/inventory_recommendation_model.pkl', 'rb') as f:
            return pickle.load(f)
    except FileNotFoundError:
        logger.error("Model file not found")
        return None
    except Exception as e:
        logger.error(f"Error loading model: {str(e)}")
        return None

@app.route('/api/inventory', methods=['GET'])
def get_inventory_recommendations():
    """API endpoint cho gợi ý nhập kho"""
    try:
        branchID = request.args.get('branchID')
        logger.info(f"Request received for branchID: {branchID}")
        
        # Tải mô hình
        model_data = load_model()
        
        if model_data is None:
            # Nếu chưa có mô hình, huấn luyện mới
            logger.info("Model not found, training new model")
            system = InventoryRecommendationSystem(**DB_CONFIG)
            if not system.train_and_save_model():
                return jsonify({'error': 'Không thể huấn luyện mô hình'}), 500
            
            model_data = load_model()
            if model_data is None:
                return jsonify({'error': 'Không thể tải mô hình'}), 500
        
        # Tạo gợi ý
        recommendations = []
        system = InventoryRecommendationSystem(**DB_CONFIG)
        
        if branchID:
            # Gợi ý cho chi nhánh cụ thể
            logger.info(f"Generating recommendations for branch: {branchID}")
            branch_recommendations = system.generate_recommendations(model_data, branchID)
            recommendations.extend(branch_recommendations)
        else:
            # Gợi ý cho tất cả chi nhánh
            logger.info("Generating recommendations for all branches")
            all_recommendations = system.generate_recommendations(model_data)
            recommendations.extend(all_recommendations)
        
        # Format response
        response = {
            'status': 'success',
            'data': recommendations,
            'count': len(recommendations)
        }
        
        logger.info(f"Returning {len(recommendations)} recommendations")
        return jsonify(response)
        
    except Exception as e:
        logger.error(f"Error in get_inventory_recommendations: {str(e)}")
        logger.error(traceback.format_exc())
        return jsonify({'error': 'Internal server error', 'details': str(e)}), 500

@app.route('/api/train', methods=['POST'])
def train_model():
    """API endpoint để huấn luyện lại mô hình"""
    try:
        system = InventoryRecommendationSystem(**DB_CONFIG)
        success = system.train_and_save_model()
        
        if success:
            return jsonify({'status': 'success', 'message': 'Mô hình đã được huấn luyện thành công'})
        else:
            return jsonify({'status': 'error', 'message': 'Không thể huấn luyện mô hình'}), 500
    except Exception as e:
        logger.error(f"Error in train_model: {str(e)}")
        logger.error(traceback.format_exc())
        return jsonify({'status': 'error', 'message': str(e)}), 500

if __name__ == '__main__':
    app.run(debug=True)