数据分析方法课程实验
本仓库统一存放四次课堂实验的 Python 源代码。实验数据由课程提供；如数据不在本仓库中，在本地按下列路径准备原始数据。
实验一：Titanic 数据处理与逻辑回归
目录：`Experiment01_Titanic_Logistic`
入口：`exp01.py`。将 titanic_student_train_polluted.csv 与 titanic_student_test_polluted.csv 放在当前目录，运行 python exp01.py。程序实现 BGD、SGD、Mini-batch GD 对照，输出损失曲线和预测文件。
实验二：Titanic 的 KNN 与神经网络
目录：`Experiment02_Titanic_KNN_ANN`
入口：`KNN.py`。准备上述两份乘客数据及课程提供的 titanic_teacher_test_ground_truth.csv，运行 python KNN.py。程序比较四个 k 值和四种学习率，并将结果保存至 results 目录。
实验三：长尾图像分类
目录：`Experiment03_LongTail_Classification`
将课程图像数据及 train.csv、sample_submission.csv 按源码要求放在 pkg 目录中，建立 out 和 fig 输出目录。按顺序运行：
python load.py
python exp1.py
python exp2.py
python exp3.py
python exp4.py
python exp5.py
python final.py
feats.py 为公共特征提取模块。final.py 的画图部分需要 NotoSansCJK 中文字体；如本地字体路径不同，请按实际环境调整。早期改进过程以实际保存的实验代码和运行记录为准。
注：1.py是可独立运行版本
实验四：变压器油温预测
目录：`Experiment04_Oil_Temperature`
将课程提供的 train_x.npy、train_y.npy、test_x.npy、sample_submission.csv 放在代码同目录。
- oil_temperature.py：原始 V1—V3 岭回归对照及特征构造（V5 依赖此文件）
- 2.py：V4 岭回归及指数加权特征
- v5.py：V5 MLP 神经网络
- v6.py：V6 动态抽样及双模型集成
在各实验目录内运行对应脚本。实验环境需要 Python、NumPy、pandas、Matplotlib、scikit-learn、SciPy、scikit-image、Pillow 和 joblib。

实验数据分析、算法说明、实际运行结果和版本迭代分析详见课程综合实验报告。
