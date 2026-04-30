import os
from datetime import datetime
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.units import cm
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Image, Table, TableStyle, PageBreak
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont

# 尝试注册中文字体
try:
    pdfmetrics.registerFont(TTFont('SimHei', 'simhei.ttf'))
    chinese_font = 'SimHei'
except:
    try:
        pdfmetrics.registerFont(TTFont('SimHei', '/usr/share/fonts/truetype/wqy/wqy-zenhei.ttc'))
        chinese_font = 'SimHei'
    except:
        chinese_font = 'Helvetica'

# 报告保存目录
REPORTS_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'results', 'reports')

def ensure_dir():
    """确保保存目录存在"""
    if not os.path.exists(REPORTS_DIR):
        os.makedirs(REPORTS_DIR)

def create_pdf_report(patient_info, prediction_result, model_info, save_path=None):
    """
    生成PDF分析报告
    
    参数:
        patient_info: 患者信息字典
            {
                'name': '患者姓名',
                'age': '年龄',
                'gender': '性别',
                'id': '病历号',
                'date': '检查日期'
            }
        prediction_result: 预测结果字典
            {
                'prediction': 0/1/2,
                'probability': 0.95,
                'heart_rate': 75,
                'qrs_width': 0.08,
                'rr_interval': 0.8,
                'f1_score': 0.9086
            }
        model_info: 模型信息字典
            {
                'model_name': 'xgboost',
                'version': 'v1.0',
                'f1_score': 0.9086,
                'timestamp': '2026-04-24T10:30:00'
            }
        save_path: 保存路径
    
    返回:
        save_path: 保存的文件路径
    """
    ensure_dir()
    
    if save_path is None:
        timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
        save_path = os.path.join(REPORTS_DIR, f'ECG_Report_{timestamp}.pdf')
    
    # 创建PDF文档
    doc = SimpleDocTemplate(
        save_path,
        pagesize=A4,
        rightMargin=2*cm,
        leftMargin=2*cm,
        topMargin=2*cm,
        bottomMargin=2*cm
    )
    
    # 样式定义
    styles = getSampleStyleSheet()
    
    title_style = ParagraphStyle(
        'CustomTitle',
        parent=styles['Heading1'],
        fontName=chinese_font,
        fontSize=24,
        textColor=colors.HexColor('#2E5090'),
        spaceAfter=30,
        alignment=1  # 居中
    )
    
    heading_style = ParagraphStyle(
        'CustomHeading',
        parent=styles['Heading2'],
        fontName=chinese_font,
        fontSize=16,
        textColor=colors.HexColor('#2E5090'),
        spaceAfter=12,
        spaceBefore=12
    )
    
    normal_style = ParagraphStyle(
        'CustomNormal',
        parent=styles['Normal'],
        fontName=chinese_font,
        fontSize=11,
        leading=16
    )
    
    # 心拍类型映射
    beat_types = {
        0: {'name': '正常窦性心律', 'color': colors.green, 'advice': '您的心电图显示正常，建议保持健康的生活方式。'},
        1: {'name': '室性早搏', 'color': colors.red, 'advice': '您的心电图显示室性早搏，建议咨询心内科医生。'},
        2: {'name': '房性早搏', 'color': colors.orange, 'advice': '您的心电图显示房性早搏，建议咨询心内科医生。'}
    }
    
    beat_type = beat_types.get(prediction_result['prediction'], beat_types[0])
    
    # 构建PDF内容
    story = []
    
    # 封面
    story.append(Paragraph("心电图分析报告", title_style))
    story.append(Spacer(1, 20))
    
    # 报告基本信息
    story.append(Paragraph("一、基本信息", heading_style))
    
    basic_data = [
        ['患者姓名', patient_info.get('name', '未知')],
        ['年龄', str(patient_info.get('age', '未知'))],
        ['性别', patient_info.get('gender', '未知')],
        ['病历号', patient_info.get('id', '未知')],
        ['检查日期', patient_info.get('date', datetime.now().strftime('%Y-%m-%d'))],
        ['报告生成时间', datetime.now().strftime('%Y-%m-%d %H:%M:%S')]
    ]
    
    basic_table = Table(basic_data, colWidths=[6*cm, 8*cm])
    basic_table.setStyle(TableStyle([
        ('BACKGROUND', (0, 0), (0, -1), colors.HexColor('#E8F0FE')),
        ('TEXTCOLOR', (0, 0), (-1, -1), colors.black),
        ('ALIGN', (0, 0), (0, -1), 'CENTER'),
        ('ALIGN', (1, 0), (1, -1), 'LEFT'),
        ('FONTNAME', (0, 0), (-1, -1), chinese_font),
        ('FONTSIZE', (0, 0), (-1, -1), 11),
        ('GRID', (0, 0), (-1, -1), 1, colors.grey),
        ('VALIGN', (0, 0), (-1, -1), 'MIDDLE'),
        ('PADDING', (0, 0), (-1, -1), 8),
    ]))
    
    story.append(basic_table)
    story.append(Spacer(1, 20))
    
    # 检测结果
    story.append(Paragraph("二、检测结果", heading_style))
    
    result_data = [
        ['检测项目', '结果', '参考范围', '状态'],
        ['心拍类型', beat_type['name'], '正常窦性心律', '异常' if prediction_result['prediction'] != 0 else '正常'],
        ['置信度', f"{prediction_result['probability']*100:.2f}%", '> 90%', '良好' if prediction_result['probability'] > 0.9 else '一般'],
        ['心率', f"{prediction_result['heart_rate']} BPM", '60-100 BPM', '正常' if 60 <= prediction_result['heart_rate'] <= 100 else '异常'],
        ['QRS宽度', f"{prediction_result['qrs_width']}s", '0.06-0.12s', '正常' if 0.06 <= prediction_result['qrs_width'] <= 0.12 else '异常'],
        ['RR间期', f"{prediction_result['rr_interval']}s", '0.6-1.0s', '正常' if 0.6 <= prediction_result['rr_interval'] <= 1.0 else '异常']
    ]
    
    result_table = Table(result_data, colWidths=[4*cm, 4*cm, 4*cm, 3*cm])
    result_table.setStyle(TableStyle([
        ('BACKGROUND', (0, 0), (-1, 0), colors.HexColor('#2E5090')),
        ('TEXTCOLOR', (0, 0), (-1, 0), colors.whitesmoke),
        ('ALIGN', (0, 0), (-1, -1), 'CENTER'),
        ('FONTNAME', (0, 0), (-1, -1), chinese_font),
        ('FONTSIZE', (0, 0), (-1, -1), 10),
        ('GRID', (0, 0), (-1, -1), 1, colors.grey),
        ('VALIGN', (0, 0), (-1, -1), 'MIDDLE'),
        ('PADDING', (0, 0), (-1, -1), 8),
        ('BACKGROUND', (0, 1), (-1, -1), colors.HexColor('#F8F9FA')),
    ]))
    
    story.append(result_table)
    story.append(Spacer(1, 20))
    
    # 模型信息
    story.append(Paragraph("三、模型信息", heading_style))
    
    model_data = [
        ['模型名称', model_info.get('model_name', '未知')],
        ['模型版本', model_info.get('version', '未知')],
        ['模型F1分数', f"{model_info.get('f1_score', 0):.4f}"],
        ['模型训练时间', model_info.get('timestamp', '未知')]
    ]
    
    model_table = Table(model_data, colWidths=[6*cm, 8*cm])
    model_table.setStyle(TableStyle([
        ('BACKGROUND', (0, 0), (0, -1), colors.HexColor('#E8F0FE')),
        ('TEXTCOLOR', (0, 0), (-1, -1), colors.black),
        ('ALIGN', (0, 0), (0, -1), 'CENTER'),
        ('ALIGN', (1, 0), (1, -1), 'LEFT'),
        ('FONTNAME', (0, 0), (-1, -1), chinese_font),
        ('FONTSIZE', (0, 0), (-1, -1), 11),
        ('GRID', (0, 0), (-1, -1), 1, colors.grey),
        ('VALIGN', (0, 0), (-1, -1), 'MIDDLE'),
        ('PADDING', (0, 0), (-1, -1), 8),
    ]))
    
    story.append(model_table)
    story.append(Spacer(1, 20))
    
    # 健康建议
    story.append(Paragraph("四、健康建议", heading_style))
    story.append(Paragraph(beat_type['advice'], normal_style))
    story.append(Spacer(1, 10))
    
    if prediction_result['prediction'] == 0:
        advice_points = [
            "1. 保持规律作息，保证充足睡眠",
            "2. 适量运动，如散步、慢跑等有氧运动",
            "3. 保持健康饮食，减少高脂肪、高盐食物摄入",
            "4. 定期体检，监测心脏健康状况",
            "5. 避免过度劳累和精神压力"
        ]
    else:
        advice_points = [
            "1. 建议尽快咨询心内科专科医生",
            "2. 避免剧烈运动和过度劳累",
            "3. 减少咖啡因和酒精摄入",
            "4. 保持情绪稳定，避免过度紧张",
            "5. 按医嘱定期复查心电图",
            "6. 如有胸闷、心悸等症状，请及时就医"
        ]
    
    for point in advice_points:
        story.append(Paragraph(point, normal_style))
        story.append(Spacer(1, 5))
    
    story.append(Spacer(1, 20))
    
    # 免责声明
    story.append(Paragraph("五、免责声明", heading_style))
    disclaimer = """
    本报告由机器学习模型自动生成，仅供参考，不能替代专业医生的诊断。
    如有任何不适，请及时就医，以专业医生的诊断为准。
    """
    story.append(Paragraph(disclaimer, normal_style))
    
    # 生成PDF
    doc.build(story)
    
    print(f"PDF报告已生成: {save_path}")
    return save_path

def generate_report_from_prediction(patient_info, prediction_result, model_info):
    """
    从预测结果生成报告
    
    参数:
        patient_info: 患者信息字典
        prediction_result: 预测结果字典
        model_info: 模型信息字典
    
    返回:
        save_path: 保存的文件路径
    """
    return create_pdf_report(patient_info, prediction_result, model_info)
