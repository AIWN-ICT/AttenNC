from copy import deepcopy
from matplotlib import pyplot as plt
from matplotlib.ticker import MultipleLocator
import matplotlib as mpl
import csv
import os
import sys
plt.rcParams['font.sans-serif'] = ['SimHei']  # 用来正常显示中文标签
plt.rcParams['axes.unicode_minus'] = False  # 用来正常显示负号
# 设置全局字体属性
mpl.rcParams['font.family'] = 'Arial'

def draw_k5():
    """绘制K=5的数据"""
    fig = plt.figure(figsize=(10, 6))
    ax = fig.add_subplot(111)

    # 设置字体格式
    font_format = {'family': 'Arial', 'size': 15}
    plt.xlabel('Number of packets sent by S', **font_format)
    plt.ylabel('decoding probability', **font_format)

    # 设置坐标轴范围0-30
    ax.set(xlim=[0, 30], ylim=[0.0, 1.0])
    # 添加网格线
    ax.grid(alpha=0.3)

    # 设置坐标轴的主刻度定位器
    ax.yaxis.set_major_locator(MultipleLocator(0.2))
    ax.xaxis.set_major_locator(MultipleLocator(5))

    # 新添加的RL-ANC线条
    l_rl_anc, = ax.plot(x_rl_anc, y_rl_anc, marker="p", linestyle="-", color="#FF69B4", markerfacecolor='none', markeredgecolor='#FF69B4',
                  linewidth=1, label='K=5, RL-ANC,N=6')
                  
    # K=5的线条，每种方法使用不同的marker
    l3, = ax.plot(x3, y3, marker="o", linestyle="-", color="#1F77B4", markerfacecolor='none', markeredgecolor='#1F77B4',
                  linewidth=1, label='K=5, RL-aided SNC,N=6')

    l4, = ax.plot(x4, y4, marker="s", linestyle="-", color="#45BD9B", markerfacecolor='none', markeredgecolor='#45BD9B',
                  linewidth=1, label='K=5, Fountain+RLNC,N=6')

    l9, = ax.plot(x9, y9, marker="^", linestyle="-", color="#9467BD", markerfacecolor='none', markeredgecolor='#9467BD',
                  linewidth=1, label='K=5, INCdeep,N=6')
    
    l11, = ax.plot(x11, y11, marker="d", linestyle="-", color="red", markerfacecolor='none',
                   markeredgecolor='red',
                   linewidth=1, label='K=5, FlexAttNC,N=6')
                   
    # l12, = ax.plot(x12, y12, marker="*", linestyle="-", color="red", markerfacecolor='none',
    #                markeredgecolor='red',
    #                linewidth=1, label='K=5, AttenNC(w/ node selection),N=6')

    plt.legend(loc='lower right', handles=[l11, l9, l_rl_anc, l4, l3], fontsize=18)
    plt.show()
    # curve文件夹的名称
    curve_folder = 'curve'
    # 确保curve文件夹存在
    if not os.path.exists(curve_folder):
        os.makedirs(curve_folder)
    # 构建完整的文件路径
    filename = os.path.join(curve_folder, f'General-N6-K5.png')
    # 保存图表到本地文件
    fig.savefig(filename, dpi=300, bbox_inches='tight', pad_inches=0)


def draw_k10():
    """绘制K=10的数据"""
    fig = plt.figure(figsize=(10, 6))
    ax = fig.add_subplot(111)

    # 设置字体格式
    font_format = {'family': 'Arial', 'size': 15}
    plt.xlabel('Number of packets sent by S', **font_format)
    plt.ylabel('decoding probability', **font_format)

    # 设置坐标轴范围0-30
    ax.set(xlim=[0, 30], ylim=[0.0, 1.0])
    # 添加网格线
    ax.grid(alpha=0.3)

    # 设置坐标轴的主刻度定位器
    ax.yaxis.set_major_locator(MultipleLocator(0.2))
    ax.xaxis.set_major_locator(MultipleLocator(5))

    # 新添加的K=10 RL-ANC线条，使用相同颜色和marker，但使用虚线
    l_rl_anc_k10, = ax.plot(x_rl_anc_k10, y_rl_anc_k10, marker="p", linestyle="-", color="#FF69B4", markerfacecolor='none', markeredgecolor='#FF69B4',
                  linewidth=1, label='K=10, RL-ANC,N=6')
                   
    # K=10的线条，使用相同颜色和marker，但使用虚线区分
    l13, = ax.plot(x13, y13, marker="o", linestyle="-", color="#1F77B4", markerfacecolor='none', markeredgecolor='#1F77B4',
                  linewidth=1, label='K=10, RL-aided SNC,N=6')

    l14, = ax.plot(x14, y14, marker="s", linestyle="-", color="#45BD9B", markerfacecolor='none', markeredgecolor='#45BD9B',
                  linewidth=1, label='K=10, Fountain+RLNC,N=6')

    l15, = ax.plot(x15, y15, marker="^", linestyle="-", color="#9467BD", markerfacecolor='none', markeredgecolor='#9467BD',
                  linewidth=1, label='K=10, INCdeep,N=6')
    
    l16, = ax.plot(x16, y16, marker="d", linestyle="-", color="red", markerfacecolor='none',
                   markeredgecolor='red',
                   linewidth=1, label='K=10, FlexAttNC,N=6')
                   
    # l17, = ax.plot(x17, y17, marker="*", linestyle="--", color="red", markerfacecolor='none',
    #                markeredgecolor='red',
    #                linewidth=1, label='K=10, AttenNC(w/ node selection),N=6')

    plt.legend(loc='lower right', handles=[l16, l15, l_rl_anc_k10, l14, l13], fontsize=17)
    plt.show()
    # curve文件夹的名称
    curve_folder = 'curve'
    # 确保curve文件夹存在
    if not os.path.exists(curve_folder):
        os.makedirs(curve_folder)
    # 构建完整的文件路径
    filename = os.path.join(curve_folder, f'General-N6-K10.png')
    # 保存图表到本地文件
    fig.savefig(filename, dpi=300, bbox_inches='tight', pad_inches=0)
    
def read_csv_data_30(data_folder, x, y, name):
    # 构建完整的文件路径
    filename = os.path.join(data_folder, f'{name}.csv')
    print(f"尝试读取文件: {filename}")
    # 打开CSV文件并读取前30行数据
    with open(filename, 'r') as csvfile:
        reader = csv.reader(csvfile)
        # 跳过标题行
        next(reader)
        # 遍历文件中的每一行，但只读取前30行
        for i in range(30):
            row = next(reader)
            if row:  # 确保行不为空
                # 将第一列的数据添加到x1列表
                x.append(int(row[0]))
                # 将第二列的数据添加到y1列表
                y.append(float(row[1]))
            else:
                break  # 如果文件中的数据少于30行，则退出循环
    return x, y

def read_csv_data_50(data_folder, x, y, name):
    # 构建完整的文件路径
    filename = os.path.join(data_folder, f'{name}.csv')
    # 打开CSV文件并读取数据
    with open(filename, 'r') as csvfile:
        reader = csv.reader(csvfile)
        # 跳过标题行
        next(reader)
        # 遍历文件中的每一行
        for row in reader:
            # 确保行不为空
            if row:
                # 将第一列的数据添加到x1列表
                x.append(int(row[0]))
                # 将第二列的数据添加到y1列表
                y.append(float(row[1]))
    return x, y

if __name__ == "__main__":
    # 获取当前脚本的路径
    script_dir = os.path.dirname(os.path.abspath(__file__))
    
    # 设置K=5和K=10的数据路径
    base_path_k5 = 'performance/K_5/N_6'
    base_path_k10 = 'performance/K_10/N_6'
    
    # 如果已经在N_6目录下运行脚本，需要调整路径
    if os.path.basename(os.getcwd()) == 'N_6':
        parent_dir = os.path.dirname(os.getcwd())
        if os.path.basename(parent_dir) == 'K_5':
            base_path_k5 = '.'
            base_path_k10 = '../../K_10/N_6'
        elif os.path.basename(parent_dir) == 'K_10':
            base_path_k5 = '../../K_5/N_6'
            base_path_k10 = '.'
    
    print(f"当前工作目录: {os.getcwd()}")
    print(f"脚本目录: {script_dir}")
    print(f"K=5数据路径: {base_path_k5}")
    print(f"K=10数据路径: {base_path_k10}")
    
    # 新增RL-ANC数据的变量
    x_rl_anc = []
    y_rl_anc = []
    
    # 新增K=10 RL-ANC数据的变量
    x_rl_anc_k10 = []
    y_rl_anc_k10 = []
    
    # K=5数据的变量
    x1 = []
    y1 = []
    x3 = []
    y3 = []
    x4 = []
    y4 = []
    x9 = []
    y9 = []
    x11 = []
    y11 = []
    x12 = []
    y12 = []
    
    # K=10数据的变量
    x13 = []
    y13 = []
    x14 = []
    y14 = []
    x15 = []
    y15 = []
    x16 = []
    y16 = []
    x17 = []
    y17 = []
    
    # 新增K=5 RL-ANC数据
    data_folder = os.path.join(base_path_k5, 'data_RL-ANC')
    name = 'General-5-6-RL-ANC'
    x_rl_anc, y_rl_anc = read_csv_data_30(data_folder, x_rl_anc, y_rl_anc, name)
    
    # 新增K=10 RL-ANC数据
    data_folder = os.path.join(base_path_k10, 'data_RL-ANC')
    name = 'General-10-6-RL-ANC'
    x_rl_anc_k10, y_rl_anc_k10 = read_csv_data_30(data_folder, x_rl_anc_k10, y_rl_anc_k10, name)
    
    # K=5 SNC数据
    data_folder = os.path.join(base_path_k5, 'data_SNC')
    name = 'General-5-6-SNC_test'
    x3, y3 = read_csv_data_30(data_folder, x3, y3, name)

    # K=5 RLNC数据
    data_folder = os.path.join(base_path_k5, 'data_RLNC')
    name = 'General-5-6-RLNC'
    x4, y4 = read_csv_data_30(data_folder, x4, y4, name)
    
    # K=5 INCdeep数据
    data_folder = os.path.join(base_path_k5, 'data_INCDeep')
    name = 'General-5-6-INCdeep'
    x9, y9 = read_csv_data_30(data_folder, x9, y9, name)
    
    # K=5 AttenNC数据
    data_folder = os.path.join(base_path_k5, 'data_AttenNC')
    name = 'General-5-6-INCdeep_LLM-gen'
    x11, y11 = read_csv_data_30(data_folder, x11, y11, name)
    
    # K=5 AttenNC-NS数据
    data_folder = os.path.join(base_path_k5, 'data_AttenNC-NS')
    name = 'General-5-6-codingchoose'
    x12, y12 = read_csv_data_30(data_folder, x12, y12, name)
    
    # K=10 SNC数据
    data_folder = os.path.join(base_path_k10, 'data_SNC')
    name = 'General-10-6-SNC_test'
    x13, y13 = read_csv_data_30(data_folder, x13, y13, name)

    # K=10 RLNC数据
    data_folder = os.path.join(base_path_k10, 'data_RLNC')
    name = 'General-10-6-RLNC'
    x14, y14 = read_csv_data_30(data_folder, x14, y14, name)
    
    # K=10 INCdeep数据
    data_folder = os.path.join(base_path_k10, 'data_INCDeep')
    name = 'General-10-6-INCdeep'
    x15, y15 = read_csv_data_30(data_folder, x15, y15, name)
    
    # K=10 AttenNC数据
    data_folder = os.path.join(base_path_k10, 'data_AttenNC')
    name = 'General-10-6-AttenNC'
    x16, y16 = read_csv_data_30(data_folder, x16, y16, name)
    
    # K=10 AttenNC-NS数据
    data_folder = os.path.join(base_path_k10, 'data_AttenNC-NS')
    name = 'General-10-6-AttenNC-NS'
    x17, y17 = read_csv_data_30(data_folder, x17, y17, name)

    draw_k5()
    draw_k10()