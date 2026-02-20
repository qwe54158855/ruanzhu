import json
import re
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import accuracy_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import LabelEncoder
import warnings

warnings.filterwarnings('ignore')


class EmotionAnalyzer:
    def __init__(self):
        self.model = self._train_model()
        self.emotion_labels = ['positive', 'neutral', 'negative']
        self.emotion_names = {
            'positive': '积极',
            'neutral': '中性',
            'negative': '消极'
        }
        self.emotion_colors = {
            'positive': '#155724',
            'neutral': '#495057',
            'negative': '#721c24'
        }

    def _train_model(self):
        """训练情感分析模型"""
        # 模拟数据集（实际应用中应使用真实数据）
        data = [
            ("今天天气真好，我散步回来吃了碗热汤面，感觉很舒服。", "positive"),
            ("早上起来感觉有点累，但还是去公园转了转。", "neutral"),
            ("今天又下雨了，出门不方便，心情有点差。", "negative"),
            ("儿子今天打电话来，说要带我去看病，真开心。", "positive"),
            ("老伴走了之后，我经常一个人在家，有点孤单。", "negative"),
            ("社区组织的活动挺有意思的，认识了新朋友。", "positive"),
            ("今天做了个简单的饭，味道还可以。", "neutral"),
            ("儿子说最近太忙，不能常来看我，有点失落。", "negative"),
            ("今天收到了孙子寄来的照片，很开心。", "positive"),
            ("天气太冷了，不想出门，有点无聊。", "negative")
        ]

        # 创建DataFrame
        df = pd.DataFrame(data, columns=['text', 'emotion'])

        # 分割数据集
        X_train, X_test, y_train, y_test = train_test_split(
            df['text'], df['emotion'], test_size=0.2, random_state=42
        )

        # 创建管道
        model = make_pipeline(
            TfidfVectorizer(max_features=5000),
            MultinomialNB()
        )

        # 训练模型
        model.fit(X_train, y_train)

        # 验证模型
        y_pred = model.predict(X_test)
        accuracy = accuracy_score(y_test, y_pred)
        print(f"情感分析模型训练完成，准确率: {accuracy:.2f}")

        return model

    def analyze_emotion(self, text: str) -> dict:
        """分析文本情感"""
        # 预处理文本
        text = self._preprocess_text(text)

        # 预测情感
        emotion = self.model.predict([text])[0]
        emotion_prob = self._get_emotion_prob(text)

        # 计算情感强度
        strength = max(emotion_prob) * 100

        # 构建结果
        result = {
            'text': text,
            'emotion': emotion,
            'emotion_name': self.emotion_names[emotion],
            'emotion_strength': strength,
            'emotion_prob': {
                'positive': emotion_prob[0],
                'neutral': emotion_prob[1],
                'negative': emotion_prob[2]
            },
            'analysis_time': 0.25  # 模拟分析时间
        }

        return result

    def _preprocess_text(self, text: str) -> str:
        """预处理文本"""
        # 转为小写
        text = text.lower()

        # 移除特殊字符
        text = re.sub(r'[^\w\s]', '', text)

        # 移除多余空格
        text = re.sub(r'\s+', ' ', text).strip()

        return text

    def _get_emotion_prob(self, text: str) -> list:
        """获取情感概率分布"""
        # 获取模型预测概率
        prob = self.model.predict_proba([text])[0]
        return prob.tolist()


class EmotionAnalysisSystem:
    def __init__(self):
        self.emotion_analyzer = EmotionAnalyzer()

    def analyze_text(self, text: str) -> dict:
        """分析文本情感"""
        return self.emotion_analyzer.analyze_emotion(text)

    def generate_report(self, result: dict) -> dict:
        """生成情感分析报告"""
        return {
            'emotion': result['emotion'],
            'emotion_name': result['emotion_name'],
            'emotion_strength': result['emotion_strength'],
            'emotion_prob': result['emotion_prob'],
            'analysis_time': result['analysis_time']
        }


# Flask Web 应用
from flask import Flask, request, jsonify, render_template
from flask_cors import CORS

app = Flask(__name__)
CORS(app)

# 初始化系统
emotion_system = EmotionAnalysisSystem()


@app.route('/')
def index():
    return render_template('index.html')


@app.route('/api/analyze', methods=['POST'])
def analyze():
    data = request.get_json()
    if not data or 'text' not in data:
        return jsonify({
            'success': False,
            'error': '缺少文本内容'
        }), 400

    text = data['text'].strip()
    if not text:
        return jsonify({
            'success': False,
            'error': '文本内容为空'
        }), 400

    try:
        result = emotion_system.analyze_text(text)
        report = emotion_system.generate_report(result)

        return jsonify({
            'success': True,
            'result': {
                'emotion': report['emotion'],
                'emotion_name': report['emotion_name'],
                'emotion_strength': report['emotion_strength'],
                'emotion_prob': report['emotion_prob'],
                'analysis_time': report['analysis_time']
            }
        })
    except Exception as e:
        return jsonify({
            'success': False,
            'error': str(e)
        }), 500


if __name__ == '__main__':
    print("=" * 60)
    print("基于情感分析的老人交流文字分类系统")
    print("=" * 60)
    print("系统启动中...")
    print("访问地址: http://localhost:5000")
    print("=" * 60)
    app.run(host='0.0.0.0', port=5000, debug=True)