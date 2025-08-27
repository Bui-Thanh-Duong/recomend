import pandas as pd
import numpy as np
import mysql.connector
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.ensemble import RandomForestRegressor
import pickle
import warnings
import os
import logging

# Configure logging
logging.basicConfig(level=logging.DEBUG)
logger = logging.getLogger(__name__)

warnings.filterwarnings('ignore')

class InventoryRecommendationSystem:
    def __init__(self, host, user, password, database):
        self.host = host
        self.user = user
        self.password = password
        self.database = database
        self.connection = None

    def connect_db(self):
        """Kết nối database"""
        try:
            self.connection = mysql.connector.connect(
                host=self.host,
                user=self.user,
                password=self.password,
                database=self.database
            )
            logger.info("Database connection successful")
            return True
        except Exception as e:
            logger.error(f"Lỗi kết nối database: {e}")
            return False

    def get_consumption_data(self):
        """Lấy dữ liệu tiêu thụ nguyên liệu"""
        query = """
        SELECT
            branch.branchID,
            branch.branch,
            ingredient.ingredientID,
            ingredient.ingredient,
            DATE(orders.ordertime) AS ThangTruoc,
            SUM(recipe.quantity * order_items.quantity) AS TongSoLuongCan,
            recipe.unit AS DonViCan,
            inventory.quantity AS SoLuongTon,
            inventory.unit AS DonViTon,
            (inventory.quantity - SUM(recipe.quantity * order_items.quantity)/1000) AS ChenhLech,
            FLOOR(inventory.quantity / (recipe.quantity/1000)) AS SoLuongMonCoTheLam
        FROM orders, order_items, recipe, ingredient, inventory, tables, branch
        WHERE orders.orderID = order_items.orderID
          AND order_items.dishID = recipe.dishID
          AND recipe.ingredientID = ingredient.ingredientID
          AND tables.tableID = orders.tableID
          AND inventory.branchID = tables.branchID
          AND inventory.ingredientID = recipe.ingredientID
          AND branch.branchID = inventory.branchID
          AND orders.status = 2
		  AND orders.ordertime >= DATE_FORMAT(CURDATE() - INTERVAL 1 MONTH, '%Y-%m-01')
		  AND orders.ordertime < DATE_FORMAT(CURDATE(), '%Y-%m-01')
        GROUP BY branch.branchID, ingredient.ingredientID

        """

        try:
            logger.info("Fetching consumption data")
            df = pd.read_sql(query, self.connection)
            logger.info(f"Consumption data shape: {df.shape}")
            return df
        except Exception as e:
            logger.error(f"Lỗi truy vấn tiêu thụ: {e}")
            return pd.DataFrame()

    def get_stockin_history(self):
        """Lấy lịch sử nhập kho"""
        query = """
                SELECT branch.branchID, branch.branch, supplier.supplierID, supplier.supplier, ingredient.ingredientID, ingredient.ingredient, stockin.quantity, stockin.price, stockin.importdate
                FROM stockin, supplier, branch, ingredient
                WHERE (branch.branchID, stockin.ingredientID, price) IN (SELECT branchID, ingredientID, MIN(price)
                                                                        FROM stockin
                                                                        GROUP BY branchID, ingredientID)
                	AND stockin.supplierID = supplier.supplierID
                    AND stockin.branchID = branch.branchID
                    AND ingredient.ingredientID = stockin.ingredientID
                ORDER BY stockin.branchID, stockin.ingredientID, stockin.price
        """

        try:
            logger.info("Fetching stockin history")
            df = pd.read_sql(query, self.connection)
            logger.info(f"Stockin history shape: {df.shape}")
            return df
        except Exception as e:
            logger.error(f"Lỗi truy vấn lịch sử nhập kho: {e}")
            return pd.DataFrame()

    def preprocess_data(self, consumption_df, stockin_df):
        """Tiền xử lý dữ liệu"""
        logger.info("Preprocessing data")
        # Xử lý dữ liệu tiêu thụ
        consumption_df['TongSoLuongCan_kg'] = consumption_df['TongSoLuongCan'] / 1000
        consumption_df['ChenhLech'] = consumption_df['SoLuongTon'] - consumption_df['TongSoLuongCan_kg']

        # Tính toán nhu cầu nhập kho
        consumption_df['NhuCauNhap'] = np.where(
            consumption_df['ChenhLech'] < 0,
            abs(consumption_df['ChenhLech']),
            0
        )

        # Xử lý dữ liệu lịch sử nhập kho
        supplier_stats = stockin_df.groupby(['ingredientID', 'supplierID', 'supplier']).agg({
            'price': ['mean', 'min', 'max', 'count'],
            'quantity': 'sum'
        }).reset_index()

        supplier_stats.columns = ['ingredientID', 'supplierID', 'supplier',
                                 'price_mean', 'price_min', 'price_max',
                                 'order_count', 'total_quantity']

        logger.info("Data preprocessing completed")
        return consumption_df, supplier_stats

    def train_recommendation_model(self, consumption_df, supplier_stats):
        """Huấn luyện mô hình gợi ý"""
        logger.info("Training recommendation model")
        # Tạo features cho mô hình
        features = consumption_df[['SoLuongTon', 'TongSoLuongCan_kg', 'ChenhLech', 'SoLuongMonCoTheLam']].copy()
        features['NhuCauNhap'] = np.where(features['ChenhLech'] < 0, abs(features['ChenhLech']), 0)
        features['Priority'] = np.where(features['NhuCauNhap'] > 0, 1, 0)

        # Chuẩn hóa dữ liệu
        scaler = StandardScaler()
        features_scaled = scaler.fit_transform(features[['SoLuongTon', 'TongSoLuongCan_kg', 'NhuCauNhap']])

        # Phân cụm nguyên liệu
        kmeans = KMeans(n_clusters=3, random_state=42)
        features['Cluster'] = kmeans.fit_predict(features_scaled)

        # Huấn luyện mô hình dự đoán nhu cầu
        X = features[['SoLuongTon', 'TongSoLuongCan_kg', 'Cluster']]
        y = features['NhuCauNhap']

        model = RandomForestRegressor(n_estimators=100, random_state=42)
        model.fit(X, y)

        logger.info("Model training completed")
        return {
            'scaler': scaler,
            'kmeans': kmeans,
            'model': model,
            'features': features,
            'supplier_stats': supplier_stats,
            'consumption_data': consumption_df
        }

    def generate_recommendations(self, model_data, branchID=None):
        """Tạo gợi ý nhập kho"""
        logger.info(f"Generating recommendations for branch: {branchID}")
        consumption_data = model_data['consumption_data']

        if branchID:
            consumption_data = consumption_data[consumption_data['branchID'] == branchID]

        recommendations = []

        for _, row in consumption_data.iterrows():

                # Tìm nhà cung cấp cho nguyên liệu này
                ingredient_suppliers = model_data['supplier_stats'][
                    model_data['supplier_stats']['ingredientID'] == row['ingredientID']
                ]

                if not ingredient_suppliers.empty:
                    # Chọn nhà cung cấp tốt nhất (giá thấp, số lượng nhiều)
                    best_supplier = ingredient_suppliers.nsmallest(1, 'price_mean').iloc[0]

                    recommendation = {
                        'branchID': row['branchID'],
                        'branch': row['branch'],
                        'ingredientID': row['ingredientID'],
                        'ingredient': row['ingredient'],
                        'quantity_month': float(row['TongSoLuongCan'])/1000,
                        'current_stock': float(row['SoLuongTon']),
                        'required_quantity': (float(row['TongSoLuongCan']* 1.05)/1000) - float(row['SoLuongTon']),
                        'recommended_quantity': max(1.0, (float(row['TongSoLuongCan']) * 1.05)/1000),  # +5% dự phòng
                        'supplierID': best_supplier['supplierID'],
                        'supplier': best_supplier['supplier'],
                        'estimated_price': int(best_supplier['price_mean']),
                    }

                    recommendations.append(recommendation)

        logger.info(f"Generated {len(recommendations)} recommendations")
        return recommendations

    def train_and_save_model(self):
        """Huấn luyện và lưu mô hình"""
        logger.info("Starting model training")
        if not self.connect_db():
            return False

        # Lấy dữ liệu
        consumption_df = self.get_consumption_data()
        stockin_df = self.get_stockin_history()

        if consumption_df.empty:
            logger.error("Consumption data is empty")
            return False

        if stockin_df.empty:
            logger.error("Stockin data is empty")
            return False

        # Tiền xử lý
        consumption_processed, supplier_stats = self.preprocess_data(consumption_df, stockin_df)

        # Huấn luyện mô hình
        model_data = self.train_recommendation_model(consumption_processed, supplier_stats)

        # Ensure models directory exists
        os.makedirs('models', exist_ok=True)

        # Lưu mô hình
        with open('models/inventory_recommendation_model.pkl', 'wb') as f:
            pickle.dump(model_data, f)

        logger.info("Mô hình đã được huấn luyện và lưu thành công!")
        return True

# Huấn luyện mô hình
if __name__ == "__main__":
    # Thông tin kết nối database
    DB_CONFIG = {
        'host': "baro1293.mysql.pythonanywhere-services.com",
        'user': "baro1293",
        'password': "03092112Dd!?!",
        'database': "baro1293$restaurant"
    }

    # Tạo và huấn luyện mô hình
    system = InventoryRecommendationSystem(**DB_CONFIG)
    system.train_and_save_model()