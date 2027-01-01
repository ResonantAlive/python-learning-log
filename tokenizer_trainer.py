import json
from pathlib import Path
from itertools import islice
from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers
import config as cfg
"""
config默认为GPTConfig,TokenizerConfig仅在tokenizer_trainer中使用。
注意：在tokenizer_trainer中不要使用实例化GPTConfig为config或cfg，以免造成误导，在本文件中，所有config导入应使用全名
example:
special_token = cfg.TokenizerConfig.special_tokens()
vocab_size = cfg.GPTConfig.vocab_size
min_frequency = cfg.TokenizerConfig.min_frequency

注意：TokenizerConfig仅包含只与训练tokenizer时所需参数有关的参数，vocab_size这类与训练、定义模型有关的均被包含入GPTConfig
注意：TokenizerConfig仅包含只与训练tokenizer时所需参数有关的参数，vocab_size这类与训练、定义模型有关的均被包含入GPTConfig
注意：TokenizerConfig仅包含只与训练tokenizer时所需参数有关的参数，vocab_size这类与训练、定义模型有关的均被包含入GPTConfig

"""



root = Path(r"D:\Project-With-GIt\Learning\dataset\train_data")

fineweb_paths = sorted(root.glob("FineWeb-edu/*.jsonl"))
cci_paths = sorted(root.glob("CCI/*.jsonl"))            #两个变量类型均为列表，文件路径的列表，sorted方法为排序整理作用为列表
acadmic_paths = sorted(root.glob("academic_data/*.jsonl"))

damaged = root / "CCI" / "part-00000-6f0afd98-d375-4d7f-8299-ac5e070bf4fc-c000.jsonl"
if damaged in cci_paths:
    cci_paths.remove(damaged)

paths = fineweb_paths + cci_paths + acadmic_paths

def iter_texts(paths):
    for path in paths:
        with path.open(encoding = "utf-8-sig") as file:
            for line in file:
                if not line.strip():
                    continue

                record = json.loads(line)
                text = record.get("text") or record.get("content")
                if isinstance(text, str) and text.strip():
                    yield text



def sample_texts(path,per_files=10000):          #per_files 控制着每个文件取条目数量
    for path in paths:
        for text in islice(iter_texts([path]),per_files):     #isliceke可以创建并返回一个新对象
            yield text


tokenizer = Tokenizer(models.BPE())         #实例化
tokenizer.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
tokenizer.decoder = decoders.ByteLevel()

#test
print(cfg.TokenizerConfig.special_tokens)
#test

trainer = trainers.BpeTrainer(
    vocab_size=cfg.GPTConfig.vocab_size,
    min_frequency=cfg.TokenizerConfig.min_frequency,
    initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
    special_tokens=cfg.TokenizerConfig.special_tokens,
)

tokenizer.train_from_iterator(sample_texts(paths), trainer=trainer)

textACAD_Main_ZN = r"# 太阳能电池的光电效应与能量转换效率\n\n### 1. 【核心概念】\n太阳能电池，俗称“光伏板”，本质上是一个将**光能直接转化为电能**的半导体装置。其核心原理基于**光电效应**：当太阳光照射到电池表面时，光子携带的能量被半导体材料吸收，激发出电子，从而产生电流。\n\n**能量转换效率**则是衡量这块“光能转换器”性能的关键指标。它表示太阳能电池将接收到的太阳光能量转化为可用电能的百分比。简单来说，如果效率是 20%，意味着每 100 瓦的太阳光能量照射在电池上，只有 20 瓦变成了电，其余 80 瓦变成了热能或反射掉了。\n\n### 2. 【深度剖析】\n\n#### 2.1 光电效应的微观机制\n光电效应并非所有光都能触发。在半导体内部，电子被束缚在原子核周围，处于“价带”。要使电子自由移动形成电流，必须给它足够的能量跨越“禁带”（Bandgap），跃迁到“导带”。\n*   **光子能量公式**：$E = h\\nu$。其中 $h$ 是普朗克常数，$\\nu$ 是光的频率。\n*   **阈值条件**：只有当光子能量大于半导体的禁带宽度（$E_g$）时，电子才能被激发。如果光子能量太低（如红外线），电子无法跃迁；如果能量太高（如紫外线），多余的能量会以热的形式散失。\n\n#### 2.2 PN 结：电流的发动机\n单纯的光激发只能产生电子 - 空穴对，它们会迅速复合。太阳能电池的核心结构是**PN 结**。\n*   **内建电场**：P 型半导体（空穴多）与 N 型半导体（电子多）接触时，界面处形成内建电场。\n*   **电荷分离**：当光生载流子产生后，内建电场会强行将电子推向 N 区，空穴推向 P 区。这种定向移动形成了电压。\n*   **外电路**：当连接导线时，电子从 N 区流出，经过负载做功，流回 P 区，形成电流。\n\n#### 2.3 能量损失的来源与效率极限\n为什么效率不能达到 100%？主要受限于以下物理机制：\n1.  **光谱失配**：太阳光包含各种波长的光。能量低于禁带宽度的光子无法激发电子（透射损失）；能量远高于禁带宽度的光子，多余能量转化为热（热化损失）。\n2.  **反射损失**：部分光线直接反射出电池表面，未进入材料内部。\n3.  **复合损失**：被激发的电子和空穴在到达电极前重新结合，能量以光或热的形式释放。\n4.  **肖克利 - 奎伊瑟极限（Shockley-Queisser Limit）**：对于单结硅电池，理论上的最大转换效率约为 **33%**。这是由半导体物理和太阳光谱特性决定的物理天花板。\n\n### 3. 【具体示例】\n\n我们以最常见的**单晶硅太阳能电池**为例进行参数分析：\n\n*   **材料特性**：硅（Si）的禁带宽度 $E_g \\approx 1.12 \\text{ eV}$。\n*   **标准测试条件（STC）**：\n    *   光照强度（辐照度）：$1000 \\text{ W/m}^2$。\n    *   电池面积：$1 \\text{ m}^2$。\n    *   入射总功率：$P_{in} = 1000 \\text{ W}$。\n*   **实际输出**：\n    *   假设该电池在标准条件下，最大输出功率（$P_{max}$）为 $200 \\text{ W}$。\n*   **效率计算**：\n    $$ \\eta = \\frac{P_{max}}{P_{in}} \\times 100\\% = \\frac{200 \\text{ W}}{1000 \\text{ W}} \\times 100\\% = 20\\% $$\n*   **分析**：这意味着有 80% 的能量损失了。其中，约 10% 因反射损失，约 20% 因光子能量不匹配（热化或透射）损失，其余因内部电阻和复合损失。\n\n### 4. 【课后测验】\n\n**问题 1：**\n从光子能量与禁带宽度的关系来看，为什么使用单一材料（单结）的太阳能电池无法利用太阳光谱中的所有能量？请结合 $E = h\\nu$ 进行解释。\n\n**问题 2：**\n某新型钙钛矿太阳能电池在测试中，接收到的太阳光功率为 $500 \\text{ W}$，测得其最大输出功率为 $225 \\text{ W}$，填充因子（Fill Factor, FF）为 0.8。请计算该电池的能量转换效率，并简述填充因子对效率的影响。\n\n---\n\n#### **解答过程**\n\n**问题 1 解答：**\n根据公式 $E = h\\nu$，光子能量与频率成正比。\n1.  **低能光子损失**：太阳光谱中包含大量红外光子。如果光子能量 $h\\nu < E_g$（禁带宽度），电子无法获得足够能量跃迁到导带，光子直接穿过材料或转化为热，无法产生电流。\n2.  **高能光子损失**：对于紫外或高能可见光光子，$h\\nu \\gg E_g$。虽然电子能被激发，但电子跃迁到导带后具有多余动能。这部分多余能量在极短时间内通过晶格振动（声子）释放，转化为热能，而非电能。\n因此，单结电池只能在一个特定的能量窗口内高效工作，无法覆盖全光谱。\n\n**问题 2 解答：**\n1.  **计算效率 ($\\eta$)**：\n    效率定义为输出电功率与输入光功率之比。\n    $$ \\eta = \\frac{P_{max}}{P_{in}} \\times 100\\% $$\n    已知 $P_{max} = 225 \\text{ W}$，$P_{in} = 500 \\text{ W}$。\n    $$ \\eta = \\frac{225}{500} \\times 100\\% = 45\\% $$\n    *(注：这是一个实验室理论值，目前商用钙钛矿效率约在 25%-30% 之间，45% 可能指叠层电池或理论极限值，此处仅做计算演示)*\n\n2.  **填充因子 (FF) 的影响**：\n    填充因子定义为 $FF = \\frac{P_{max}}{V_{oc} \\times I_{sc}}$（开路电压与短路电流的乘积）。\n    FF 反映了电池内部串联电阻和并联电阻造成的损耗。FF 越接近 1（理想值为 1），说明电池在最大功率点附近的输出特性越“方正”，内部损耗越小。\n    在本题中，虽然题目未给出 $V_{oc}$ 和 $I_{sc}$，但 FF 是决定最终输出功率 $P_{max}$ 的关键参数。如果 FF 较低，说明即使光生电流和电压很高，实际能输出的功率也会大打折扣。\n\n### 5. 【简短思考】\n理解太阳能电池效率，不仅是计算数字，更是理解**能量守恒与熵增**的过程。光能转化为电能是一个高度有序的过程，而自然界总是趋向于无序（热能）。每一次能量转换，必然伴随着“代价”。提高电池效率的本质，就是不断逼近物理定律设定的“最小代价”边界。"
textEN = r"Scott AFB ,\nScott Air Force Base (Scott AFB) is more than just an installation; it’s a dynamic hub for military aviation evolution. Nestled in Illinois, just a stone’s throw from St. Louis, this base plays a significant role in shaping the future of military logistics, communication, and aerospace technology. As the years roll on, Scott AFB’s commitment to innovation has placed it at the forefront of military aviation advancements.\nA Historic Look Back\nEstablished in 1917, Scott AFB has woven its legacy into the fabric of American military history. Originally a training base for military pilots during World War I, it has evolved over the decades to meet the ever-changing demands of national defense.\n- Key Milestones:\n- World War I: Training ground for military pilots.\n- World War II: Served as a central training facility as airpower became critical.\n- Cold War Era: Expanded its role in logistics, leading to the establishment of the Military Airlift Command (MAC).\n- Modern Day: Supports the Air Mobility Command (AMC) and is involved in joint operations.\nThis storied background sets the stage for Scott AFB to be a leading force in military aviation innovation today.\nThe Heart of Air Mobility\nScott AFB is home to the Air Mobility Command, which oversees the Air Force’s global airlift operations. This command is crucial for transporting troops and supplies around the world, enabling rapid response to any crisis.\nKey Functions of the Air Mobility Command:\n- Troop Transport: Ensuring military personnel reach their destinations swiftly and safely.\n- Strategic Airlift: Moving heavy equipment and supplies during large-scale operations.\n- Aeromedical Evacuation: Providing timely medical care by moving injured soldiers from the battlefield to treatment facilities.\nThe emphasis on air mobility not only enhances military operations but also signifies the importance of logistics in modern warfare.\nA Technological Renaissance\nInnovation at Scott AFB goes beyond traditional aviation methods. The base has become a testing ground for cutting-edge technologies that redefine how air operations are conducted.\n- Unmanned Aerial Vehicles (UAVs): Scott AFB has played a pivotal role in integrating drones into military strategy, allowing for surveillance and reconnaissance missions without risking pilot lives.\n- Adaptive Force Package: This revolutionary concept enables rapid adjustment of forces based on real-time data, improving operational effectiveness during missions.\n- Cybersecurity Measures: As technology advances, so do the threats. Scott AFB is at the forefront of developing robust cybersecurity strategies to protect its systems from potential breaches.\nThese innovations not only bolster national security but also ensure that the Air Force remains a step ahead of emerging challenges.\nCollaboration and Partnership\nScott AFB thrives on collaboration, both within the military branches and with civilian organizations. This collaborative spirit fosters an environment where ideas flourish and advancements are made.\nWhy Collaboration Matters:\n- Resource Sharing: Partnerships with civilian tech companies bring fresh perspectives and technologies to military applications.\n- Joint Training Exercises: Collaborating with other branches enhances operational effectiveness and builds camaraderie among service members.\n- Community Involvement: Engaging with local communities helps to bridge the gap between military life and civilian understanding, fostering mutual support.\nScott AFB exemplifies how different sectors can collaborate to achieve shared goals in national defense.\nTraining and Development\nAt the heart of innovation is a commitment to continuous learning. Scott AFB prioritizes training for its personnel, ensuring they are equipped to handle the latest technologies and strategies.\nKey Training Programs:\n- Advanced Airlift Tactics Training: This program prepares personnel for the complexities of modern air mobility operations.\n- Cybersecurity Training: With the rise of digital threats, comprehensive cybersecurity education is essential for protecting sensitive information.\n- Joint Force Training: Inter-service training exercises help develop a cohesive military culture and improve coordination during operations.\nBy investing in personnel training, Scott AFB sustains its legacy of excellence in military aviation.\nEngaging the Community\nScott AFB doesn’t just serve its personnel; it also plays an integral role in the local community. The base forges strong ties with nearby towns, creating a supportive environment for military families and civilians alike.\nCommunity Engagement Strategies:\n- Open Houses and Airshows: These events invite community members to learn more about the base’s operations and celebrate military aviation.\n- Volunteer Programs: Service members often engage in local charities, investing time and resources in community development.\n- Educational Initiatives: Partnerships with local schools foster interest in STEM fields, paving the way for the next generation of innovators.\nThese efforts create a sense of unity and understanding between military and civilian lives, enhancing the overall support network for service members.\nFuture Outlook: Continued Innovation\nAs we look to the future, Scott AFB is poised to remain a cornerstone of military aviation innovation. The ongoing challenges in global security demand a proactive approach to technology and strategy development.\nTrends to Watch:\n- Artificial Intelligence: The integration of AI in logistics and decision-making processes will improve operational efficiency.\n- Sustainability Initiatives: As the military looks to minimize its carbon footprint, Scott AFB is exploring greener technologies in aviation.\n- International Collaboration: Working with allied nations to develop joint capabilities ensures that airmen are ready to face global challenges.\nThe future not only looks bright for Scott AFB but is also indicative of a forward-thinking approach to military operations.\nBringing It All Together\nScott AFB stands as a shining example of military excellence, a fact reflected in its deep-rooted history, cutting-edge technology, collaborative spirit, and commitment to training. It embodies the essence of what it means to innovate within the military aviation sphere.\nWhether you are a service member, a civilian, or someone interested in the future of military operations, it’s clear that Scott AFB will continue to play a pivotal role in shaping military aviation for years to come.\nJoin the Conversation\nWe invite you to share your thoughts on Scott AFB and the future of military aviation. How do you think innovation will shape tomorrow’s military landscape? Join us in this exciting conversation and stay connected to see how Scott AFB continues to lead the charge in military aviation.\nImage Source: Wikimedia Commons\n- Historic Significance: Understanding Scott AFB’s journey helps appreciate its current role.\n- Innovation is Key: The integration of new technologies is essential for modern military strategies.\n- Collaboration is Powerful: Engaging with civilians and other military branches fosters a culture of shared success.\n- Community Matters: Local ties enhance support for military operations.\n- The Future is Bright: With emerging technologies, Scott AFB is set to continue leading in military aviation innovation.\nIn sum, Scott AFB’s legacy is not only about its past but also about its commitment to redefining what it means to be at the forefront of military aviation."

encoded_ZN = tokenizer.encode(textACAD_Main_ZN)
encoded_EN = tokenizer.encode(textEN)

print(tokenizer.get_vocab_size())

print("ZN:")
print(encoded_ZN.ids)
print("__________ZN_len____________")
print("tokenizer前长度",len(textACAD_Main_ZN))
print("tokenizer后长度",len(encoded_ZN.ids))
print("率：",len(textACAD_Main_ZN)/len(encoded_ZN.ids))
print("EN:")
print(encoded_EN.ids)
print("__________EN_len____________")
print("tokenizer前长度", len(textEN))
print("tokenizer后长度", len(encoded_EN.ids))
print("率：", len(textEN) / len(encoded_EN.ids))

assert tokenizer.decode(encoded_ZN.ids) == textACAD_Main_ZN , "When decode the token which comes form ZN, something went wrong :("
assert tokenizer.decode(encoded_EN.ids) == textEN , "When decode the token which comes form EN, something went wrong :("
#通过断言检查是否能无损转换token

output_path = Path(__file__).with_name("tokenizer.json")
tokenizer.save(str(output_path))