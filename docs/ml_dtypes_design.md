# ml_dtypes 设计文档（Design Doc）

> 适用范围：本文基于仓库当前实现（`ml_dtypes/__init__.py` 显示版本 `0.5.4`）撰写，重点解释 **ml_dtypes 是什么、为什么需要它、如何实现、各模块职责、以及如何扩展**。

---

## 1. 背景与目标

### 1.1 ml_dtypes 是什么

`ml_dtypes` 是一个 **独立的 NumPy dtype 扩展实现**：它把若干机器学习生态中常用、但 NumPy 本身未内置（或尚未标准化/普及）的数值格式，做成可在 NumPy 中使用的 dtype 和 scalar 类型，并提供：

- **dtype 注册**：`np.dtype("bfloat16")` / `np.dtype("float8_e5m2")` 等字符串名可直接解析。
- **标量类型**：`ml_dtypes.bfloat16(1.0)`、`ml_dtypes.float8_e4m3fn(…)` 等。
- **基本运算与 NumPy ufunc 支持**：`np.add/np.exp/np.isfinite/np.nextafter/...` 在这些 dtype 上能工作（通过注册 ufunc loop）。
- **转换与 cast 规则**：`astype`、`np.can_cast` 等按约定工作。
- **`finfo` / `iinfo`**：为这些非标准 dtype 提供类似 `np.finfo`/`np.iinfo` 的信息对象。

其核心定位是：**把“机器学习库里常见的低精度/特殊精度数值类型”带到 NumPy 生态中，以便数据准备、调试、互操作、序列化等环节更顺畅**。

### 1.2 主要支持的类型（概览）

（详见 `README.md`）

- **`bfloat16`**：16-bit 截断 float32（8 exponent + 7 mantissa）。
- **8-bit 浮点**：`float8_e3m4`、`float8_e4m3`、`float8_e5m2` 以及若干 “fn/fnuz/b11” 等变体。
- **MX microscaling 的子字节浮点原子类型**：`float4_e2m1fn`、`float6_e2m3fn`、`float6_e3m2fn`。
- **窄整数（2/4 bit）**：`int2`、`int4`、`uint2`、`uint4`（注意：**内存中按 byte 解包存储**，不是 packed bit）。

### 1.3 设计目标

- **与 NumPy 深度集成**：dtype/标量/array/ufunc/astype/np.dtype(string) 尽可能自然。
- **在 Python 层保持轻量**：核心逻辑放在 C++ 扩展，Python 仅做薄封装与信息类（`finfo/iinfo`）。
- **数值语义清晰**：对 NaN/Inf/±0、饱和(saturate)/截断(truncate)/舍入(round-to-nearest-even) 等行为明确。
- **跨平台与 NumPy 版本兼容**：兼容 NumPy 1.x 与 2.0 ABI 过渡（见 `custom_float.h` / `intn_numpy.h` 的处理）。
- **线程/解释器演进兼容**：关注 free-threading（`Py_GIL_DISABLED` 分支）与尽量减少 GIL 需求的实现方式。

### 1.4 非目标（边界）

- **不实现 NumPy 子字节 stride/padding 的底层变更**：`int2/int4` 采用 byte-unpacked 表示。
- **不追求硬件原生算子**：大多数 ufunc 通过 float32 计算再回写低精度（性能不是首要）。
- **不承诺完全复刻某一 ML 框架的所有低精度算术细节**：主要保证可用性与可预期性。

---

## 2. 高层架构

### 2.1 组件拆分

`ml_dtypes` 可视为三层：

1. **数值类型实现层（C++ header-only 为主）**
   - `ml_dtypes/include/float8.h`：float8 家族与转换、`std::numeric_limits` 特化等。
   - `ml_dtypes/include/mxfloat.h`：MX 子字节浮点（4/6 bit）原子类型实现。
   - `ml_dtypes/include/intn.h`：窄整数 `intN` 模板（在低 N 位存值）。

2. **NumPy 绑定与注册层（C++ 扩展模块）**
   - `ml_dtypes/_src/dtypes.cc`：定义 dtype 元数据（TypeDescriptor）并在模块初始化时注册 dtype、cast、以及部分跨自定义类型的 cast。
   - `ml_dtypes/_src/custom_float.h`：自定义浮点 dtype 的 NumPy descriptor / scalar type / arrfuncs / cast / ufunc 注册。
   - `ml_dtypes/_src/intn_numpy.h`：自定义窄整数 dtype 的对应注册与行为实现。
   - `ml_dtypes/_src/ufuncs.h`：ufunc loop 的注册框架与大量按 float32 语义实现的运算 functor。
   - `ml_dtypes/_src/numpy.h` + `ml_dtypes/_src/numpy.cc`：NumPy C-API 导入封装。

3. **Python API 层（薄封装）**
   - `ml_dtypes/__init__.py`：导出符号并触发扩展导入（间接完成 dtype 注册）。
   - `ml_dtypes/_finfo.py`：为自定义浮点提供 `finfo`。
   - `ml_dtypes/_iinfo.py`：为自定义窄整数提供 `iinfo`。

### 2.2 初始化与数据流（从 import 到可用）

当用户 `import ml_dtypes`：

1. Python 导入 `ml_dtypes._ml_dtypes_ext`（C++ 扩展模块）。
2. 扩展模块的 `PyInit__ml_dtypes_ext()` 执行：
   - 调用 `Initialize()`：
     - `ImportNumpy()`：`import_array1()` 初始化 NumPy C-API
     - `import_umath1(false)`：初始化 ufunc 相关 API
     - `RegisterFloatDtype<T>` / `RegisterIntNDtype<T>`：注册 dtype 与其 NumPy 行为
     - 注册 cast（NumPy cast func + can_cast 规则）
     - 注册 ufunc loop
   - 把各 dtype 对应的 Python 类型对象挂到模块属性上（例如 `m.float8_e5m2`）
3. `ml_dtypes/__init__.py` 再把这些类型从扩展模块 re-export 到包顶层。

结果是：

- `ml_dtypes.float8_e4m3` 是一个 NumPy scalar type（`np.generic` 的子类）。
- `np.dtype('float8_e4m3')` 能工作（通过向 `numpy.sctypeDict` 注入）。
- `np.array([...], dtype=ml_dtypes.float8_e4m3)` 与相关 ufunc 能工作（arrfuncs + ufunc loops）。

---

## 3. 目录结构与模块职责

### 3.1 Python 包

- `ml_dtypes/__init__.py`
  - **职责**：定义 `__version__`、`__all__`，并从扩展模块导出 dtype 类型；同时导出 `finfo/iinfo`。
  - **关键点**：导入扩展模块这一动作会触发 dtype 注册（“import side-effect” 是设计的一部分）。

- `ml_dtypes/_finfo.py`
  - **职责**：实现 `ml_dtypes.finfo`（覆盖/扩展 `np.finfo`）。
  - **策略**：对每个自定义浮点 dtype 构造一个缓存的 `np.finfo` 实例（通过 `object.__new__(np.finfo)` 手动填字段）。
  - **好处**：避免让 NumPy 自己去推导这些 dtype 的机器参数（很多 dtype 并不完全遵循 IEEE754 或具备 Inf/NaN）。

- `ml_dtypes/_iinfo.py`
  - **职责**：实现 `ml_dtypes.iinfo`（覆盖/扩展 `np.iinfo`）。
  - **策略**：对 `int2/int4/uint2/uint4` 直接给出 min/max/bits/kind；其他类型委托给 `np.iinfo`。

### 3.2 C++ 扩展（NumPy 绑定）

- `ml_dtypes/_src/dtypes.cc`
  - **职责**：
    - 为每个 dtype 定义 `TypeDescriptor<T>` 特化，指定 dtype 名称、docstring、NumPy 的 kind/type/byteorder 等元信息。
    - 模块初始化入口：注册 dtype、cast、并导出 Python 类型对象到模块。
  - **关键设计点**：
    - 使用 `TypeDescriptor<T>::kNpyDescrKind` 控制 NumPy 对 dtype 的“分类”；为了避免冲突，许多类型使用 `'V'`（void）作为 kind。
    - 在 `Initialize()` 中集中调用 `RegisterFloatDtype` / `RegisterIntNDtype`。
    - 额外注册“自定义类型之间”的 cast（例如 float8 之间通过 `float` 作为中间类型）。

- `ml_dtypes/_src/custom_float.h`
  - **职责**：为“自定义浮点 dtype”实现一整套 NumPy dtype 支持：
    - 定义 Python scalar 类型（`PyType_FromSpecWithBases`）。
    - 构造并注册 NumPy dtype descriptor（`PyArray_RegisterDataType`）。
    - 提供 arrfuncs（getitem/setitem/compare/copyswap/fill/dot/argmax/argmin…）。
    - 注册与内置 dtype 的 cast（`PyArray_RegisterCastFunc`）与 can_cast 规则（`PyArray_RegisterCanCast`）。
    - 注册 ufunc loop（大量 ufunc）。

- `ml_dtypes/_src/intn_numpy.h`
  - **职责**：与 `custom_float.h` 类似，但面向 `int2/int4/uint2/uint4`：
    - scalar 类型构造、dtype descriptor、arrfuncs。
    - cast 规则（数值转换以 int 为中间语义，浮点转 int 带溢出/NaN/Inf 处理）。
    - 注册一部分整数 ufunc（add/subtract/multiply/floor_divide/remainder 等）。
  - **关键点**：显式在标量构造与 setitem 中做范围检查并抛异常，但 `astype` 路径更宽松（匹配 NumPy 的“cast 时可通过警告/截断”惯例）。

- `ml_dtypes/_src/ufuncs.h`
  - **职责**：
    - 提供模板 `UFunc` / `UFunc2`，把 C++ functor 适配成 NumPy ufunc loop 的函数指针签名。
    - 提供 `RegisterUFunc`：基于 ufunc 名称从 `numpy` 模块拿到 `PyUFuncObject*`，并为指定 dtype 注册 loop。
    - 定义大量 functor：算术、比较、三角、log/exp、isfinite/isnan、nextafter/spacing 等。
  - **策略**：大多数 functor 通过 `static_cast<float>(a)` 在 float32 上计算，再 cast 回目标 dtype。

- `ml_dtypes/_src/numpy.h` + `ml_dtypes/_src/numpy.cc`
  - **职责**：封装 NumPy C-API 的导入与 `PY_ARRAY_UNIQUE_SYMBOL` 管理，避免多编译单元下的链接/符号问题。

### 3.3 C++ 数值类型实现（include）

这些头文件与 NumPy 无关，属于“值类型与转换语义”的实现基础。

- `ml_dtypes/include/float8.h`
  - **float8 基类**：`float8_base<Derived>` 保存 8-bit `rep_`，提供：
    - 从 int/float/bfloat16/half 构造（通过 `ConvertFrom`）
    - 向 float/double/bfloat16/half 转换（通过 `ConvertTo`）
    - 算术运算符（通过 float32 运算）
    - 比较（考虑 NaN unordered）
    - 饱和/截断控制（模板参数 `kSaturate/kTruncate`）
  - **各变体类型**：`float8_e3m4` / `float8_e4m3` / `float8_e4m3fn` / `float8_e4m3fnuz` / `float8_e4m3b11fnuz` / `float8_e5m2` / `float8_e5m2fnuz` / `float8_e8m0fnu`
  - **`std::numeric_limits` 特化**：为每种 float8 给出 min/max/epsilon/denorm_min/指数范围等。
  - **关键兼容点**：
    - `fn/fnuz` 变体通常 **没有 infinity**，甚至有特殊 NaN 编码或 “unsigned zero” 行为。
    - `float8_e8m0fnu` 是 **无符号**、无零、mantissa=0 的指数缩放格式（OCP MX scale）。
    - 为 Eigen 提供 `isnan/isinf/isfinite` 的 workaround（aarch64 兼容）。

- `ml_dtypes/include/mxfloat.h`
  - 实现 MX 子字节浮点“原子类型”：`float4_e2m1fn`、`float6_e2m3fn`、`float6_e3m2fn`。
  - 这些类型使用 8-bit storage，但逻辑位宽是 4/6 bit，最高多出的位未用或用于实现细节。
  - 通常 **无 Inf/NaN**（按规范），溢出时倾向于饱和到 max/lowest。
  - 同样提供 `numeric_limits` 与转换 traits（复用 float8 的转换框架）。

- `ml_dtypes/include/intn.h`
  - `template<int N, typename UnderlyingTy> struct intN`
    - 以 byte 存储，低 N 位有效，高位忽略。
    - signed 与 unsigned 通过 `UnderlyingTy=int8_t/uint8_t` 区分。
    - 提供算术/位运算/比较/自增自减等，值域按 N 位环绕或符号扩展语义处理。
  - 提供 `using int2/int4/uint2/uint4` 等别名与 `std::numeric_limits` 特化。

---

## 4. 关键实现机制详解

### 4.1 TypeDescriptor：把 C++ 类型映射到 NumPy dtype 元信息

`ml_dtypes/_src/dtypes.cc` 为每个 dtype 定义 `TypeDescriptor<T>` 特化，描述：

- **Python/NumPy 侧名称**
  - `kTypeName`: 例如 `"float8_e4m3fnuz"`
  - `kQualifiedTypeName`: 例如 `"ml_dtypes.float8_e4m3fnuz"`
  - `kTpDoc`: Python type 的 docstring

- **NumPy descriptor 关键字段**
  - `kNpyDescrKind`: dtype.kind（例如 `'f'` float，或 `'V'` void）
  - `kNpyDescrType`: dtype.char（单字符编码，需尽量避免与现有冲突）
  - `kNpyDescrByteorder`: 字节序，通常 `'='`（native）

#### 为什么大量 dtype 使用 kind = `'V'`

NumPy 有一个历史约束：它倾向于认为 **“同 kind + 同 itemsize 的 dtype 是等价的”**。

对于 1-byte 的 float8（或 2-byte 的 bfloat16 vs float16），如果用 `kind='f'` + `itemsize=1/2`，会与现有或其他自定义 dtype 发生等价/冲突。

因此：

- `bfloat16` 使用 `kNpyDescrKind='V'`，避免与 `float16`（kind `'f'` size 2）被认为相同。
- 多种 float8 也使用 `'V'`，避免 1-byte float8 之间互相“撞车”。
- 但 `float8_e5m2` 被当作“相对自然的 IEEE 754 float8”，在 `dtypes.cc` 中把它标成 `kind='f'`（便于 NumPy 在某些 promotion 中把它当 float 类）。

这种选择的代价是：当 kind 是 `'V'` 时，NumPy 对它的某些“标量提升/类型推广”行为会更保守（测试里也特别说明：未来可能会尝试改成更具体的基类，但要小心 NumPy 假设）。

#### dtype.char（`kNpyDescrType`）的唯一性问题

NumPy dtype 使用单字符 `type char` 标识（类似 `np.dtype('f4')` 的 `'f'`+size 体系，以及更早的 `dtype.char` 约定）。`ml_dtypes` 为自定义 dtype 选择了一些字符（如 `'E'`、`'3'`、`'7'`、`'4'`、`'G'`、`'5'`…），代码里也明确注明：

- **无法在进程级别绝对保证不冲突**（尤其是用户安装了其他 dtype 扩展包时）。
- 实际工程上通过“选择较冷门字符 + kind 规避 + 名称注入 sctypeDict”降低冲突概率。

---

### 4.2 自定义 dtype 如何在 NumPy 中“长得像”内置 dtype

NumPy C-API 中，一个 dtype 至少需要：

- 一个 **dtype descriptor**（`PyArray_Descr` / `PyArray_DescrProto`），描述 itemsize、对齐、kind/type、arrfuncs 等。
- 一个 **Python scalar type**（`PyTypeObject`），代表 0-d 标量值（如 `np.float32(1.0)`）。
- 一组 **array function hooks**（`PyArray_ArrFuncs`），提供 getitem/setitem/compare/copySwap 等基本行为。
- 若希望与 `np.add` 等 ufunc 正常工作，还需要注册 **ufunc loop**。

`ml_dtypes` 把这套逻辑模板化为两类：

- 浮点类：`RegisterFloatDtype<T>`（`custom_float.h`）
- 窄整数类：`RegisterIntNDtype<T>`（`intn_numpy.h`）

两者结构高度相似：区别主要在于 setitem/cast/ufunc 集合与越界/NaN 处理语义。

---

### 4.3 Python scalar type：`PyType_FromSpecWithBases`

以自定义浮点为例（`custom_float.h`）：

1. 通过 `PyType_Spec` + `PyType_Slot[]` 定义一个 Python 类型：
   - `tp_new`：构造函数（支持从 Python float/int、NumPy scalar、0-d array、字符串等构造）
   - `tp_repr` / `tp_str`
   - `tp_hash`
   - `tp_richcompare`
   - 一些 `nb_*` 数值协议（add/sub/mul/truediv/neg/int/float…）

2. 用 `PyType_FromSpecWithBases(spec, bases)` 创建类型对象。
   - bases 选择 `PyGenericArrType_Type`（注释说明：更理想的是 `PyFloatingArrType`/`PyNumberArrType`，但会触发 NumPy 对 kind='V' 的一些假设问题）。

3. 设置 `__module__ = "ml_dtypes"`，保证 `repr` 与 pickling 等表现更像标准类型。

4. 把这个类型对象保存在 `TypeDescriptor<T>::type_ptr`，供后续 dtype descriptor 与模块导出使用。

对应的标量实例布局由 `PyCustomFloat<T>` 定义：

- `PyObject_HEAD`
- `T value;`（C++ 值类型，例如 `Eigen::bfloat16` 或 `ml_dtypes::float8_e4m3`）

同理，窄整数标量由 `PyIntN<T>` 承载。

#### 构造逻辑的要点（以浮点为例）

`PyCustomFloat_New<T>` 大致支持以下输入：

- **同类型**：直接返回（增加 refcount）
- **Python float / int**：转换为 `T`（目前 float 类型也支持从 Python int 构造，见 `CHANGELOG 0.5.4`）
- **NumPy scalar（half/float/double/longdouble/integer）**：通过 `PyArray_ScalarAsCtype` 等读出，再转到 `T`
- **0-d array**：必要时先 cast 到 `T`，再读数据
- **字符串**：先 `PyFloat_FromString` 再 cast

范围/溢出行为依赖底层 `T` 的转换语义；对于整数型 `int2/int4`，构造时会显式检查 `NaN/Inf/超范围` 并抛异常（见 `intn_numpy.h`）。

---

### 4.4 NumPy dtype descriptor：arrfuncs + RegisterDataType

#### 4.4.1 arrfuncs（`PyArray_ArrFuncs`）提供的核心能力

以浮点为例，`RegisterFloatDtype<T>` 会：

1. `PyArray_InitArrFuncs(&arr_funcs)`
2. 覆盖关键函数指针：
   - `getitem`：从原始内存读出 `T`，转换为 Python object（这里返回 `PyFloat`，而不是自定义 scalar；这是一个重要设计选择）
   - `setitem`：从 Python object 转成 `T`，写入内存
   - `copyswapn` / `copyswap`：支持 endian swap 与复制（16-bit 类型需要 byteswap；8-bit 不需要）
   - `nonzero`：决定真值（`x != 0`）
   - `fill`：用于 `np.arange` 等填充逻辑
   - `dotfunc`：用于 dot（这里用 float32 accumulate，然后 cast 回 `T`）
   - `compare` / `comparefunc`：排序/比较使用（包含 NaN 排序策略）
   - `argmax` / `argmin`：与 NumPy 语义对齐（NaN 处理与停止规则）

整数 `intN` 的 arrfuncs 类似，但 `getitem` 返回 `PyLong`。

#### 4.4.2 descriptor 构造：NumPy 2.0 ABI 过渡

NumPy 2.0 对 dtype descriptor 的内部结构与生命周期管理做了较大调整。`ml_dtypes` 用以下策略兼容：

- 用条件宏把 `PyArray_DescrProto` 在 NumPy < 2.0 时 typedef 成 `PyArray_Descr`：
  - `#if NPY_ABI_VERSION < 0x02000000`
  - `#define PyArray_DescrProto PyArray_Descr`
- 用一个“proto”结构（`GetCustomFloatDescrProto<T>()` / `GetIntNDescrProto<T>()`）填好字段（typeobj/kind/type/elsize/alignment/arrfuncs 等）。
- 调用 `PyArray_RegisterDataType(&descr_proto)` 完成注册，返回一个 `type_num`（存到 `TypeDescriptor<T>::npy_type`）。
- 再通过 `PyArray_DescrFromType(npy_type)` 获取真实的 descriptor 指针。

代码里注明了一个现实取舍：**descriptor 指针目前被“故意泄漏”**（TODO：实现更好的模块析构管理）。这通常是 C-API 扩展里常见的权衡：dtype 注册的生命周期往往等同于进程生命周期，泄漏影响可接受。

#### 4.4.3 让 `np.dtype("name")` 工作：注入 `numpy.sctypeDict`

注册 dtype 后，`RegisterFloatDtype`/`RegisterIntNDtype` 还会：

- `numpy.sctypeDict[kTypeName] = type_ptr`

这使得：

- `np.dtype("float8_e4m3fnuz")` 能解析到正确 dtype。
- `dtype.type` 会是对应的 Python scalar type。

另外也会在类型对象上设置 `dtype` 属性指向 descriptor，支持 `ml_dtypes.float8_e4m3fnuz.dtype` 这类访问。

---

### 4.5 cast：从“能转换”到“怎么转换”再到“是否 safe”

`ml_dtypes` 的 cast 体系可以分三层：

1. **转换实现（cast func）**：告诉 NumPy “从 A 到 B 的数组 cast 如何逐元素计算”
2. **可转换关系（can_cast）**：告诉 NumPy `np.can_cast(a, b, casting="safe")` 是否为真
3. **自定义 dtype 之间的额外 cast**：例如 float8 相互转换（NumPy 内置不会知道）

#### 4.5.1 与内置 dtype 的 cast：基于模板的逐元素转换

在 `custom_float.h`，`RegisterFloatCasts<T>()` 会为大量内置 dtype 注册 cast：

- half/float/double/longdouble
- bool、各种 int/uint（含 int/long/longlong 的平台差异）
- complex（按 NumPy 约定：转 float 时丢弃 imag）

其核心是 `RegisterCustomFloatCast<T, OtherT>()`，它会：

- `PyArray_RegisterCastFunc(descr_of_OtherT, dtype_T, NPyCast<OtherT, T>)`
- `PyArray_RegisterCastFunc(descr_of_T, dtype_OtherT, NPyCast<T, OtherT>)`

其中 `NPyCast` 的策略是：

- 逐元素做 `CastToFloat(from[i])`（对 complex 取 real）
- 再 cast 成目标类型并写入

这种实现保证了：

- 行为可预测（基本与 `float32` 语义一致，最后量化回低精度）
- 实现简单且跨平台
- 对于非 IEEE 754 类型（如无 Inf/NaN 的 mxfloat）也能统一处理

但代价是性能一般（大量 ufunc/cast 都走 float32）。

#### 4.5.2 “safe cast” 规则（`PyArray_RegisterCanCast`）

NumPy 的 `np.can_cast(x, y, casting="safe")` 依赖注册的安全性规则。`ml_dtypes` 为自定义浮点 dtype 注册的 safe 规则（见 `RegisterFloatCasts` 末尾）大体是：

- **T -> float/complex** 是 safe（`T` 的信息不一定完全保留，但 NumPy 的 safe 定义更偏向“不抛异常/不产生不可表示值”，具体以 NumPy 规则为准）
- **bool/byte/ubyte -> T** 被标记为 safe（可表示范围内）
- 其他类型默认不 safe（例如任意大整数到 float8 可能溢出/舍入）

对应测试在 `custom_float_test.py::testCanCast` 中明确列出允许的 safe cast 组合。

#### 4.5.3 自定义浮点 dtype 之间的 cast：通过 `float` 作为中间类型

NumPy 并不会自动知道“两个第三方 dtype”如何互转，因此 `dtypes.cc` 的 `Initialize()` 还额外注册了自定义 float dtype 之间的 cast：

- `RegisterAllFloatCasts<bfloat16, float8_*, float6_*, float4_*>();`
- 对 `float8_e8m0fnu` 特殊处理：只注册与 `bfloat16` 互转（测试也验证了这点）。

实现方式是 `PyCast<From, To, Via>`：

```text
To(x) = static_cast<To>(static_cast<Via>(x))
```

这里 `Via` 常为 `float`。这样做的好处是：

- 不需要为每对 dtype 编写专门的 bit-level 转换
- 把转换语义统一到 float32 的“参考实现”

#### 4.5.4 窄整数 intN 的 cast 语义差异

`intn_numpy.h` 中的 `CastToIntN<T>` / `NPyIntN_SetItem` 对“构造/写入”更严格：

- `NaN`：`ValueError`
- `Inf`：`OverflowError`
- 超出表示范围：`OverflowError`（错误信息为 `out of range value cannot be converted to int4` 等）

但对 `astype` 这类数组 cast 路径：

- 内部 `IntegerCast` 会先把源值转成 `int`（`CastToInt`），遇到 NaN/Inf/溢出时返回 0，整体更贴近 NumPy 的“cast 不一定抛异常，但可能产生 warning/无效值”的风格。

测试 `intn_test.py::testCastFailure` 也刻意区分了：

- `scalar_type(np.nan)` 需要抛异常
- `np.array(np.nan).astype(scalar_type)` 不应抛异常（允许 warning/errstate）

---

### 4.6 ufunc：如何让 `np.add/np.exp/...` 在自定义 dtype 上运行

NumPy 的 ufunc 机制允许为同一个 ufunc（如 `np.add`）注册多套 loop，实现不同 dtype 组合的计算。

`ml_dtypes` 的策略是：为每个自定义 dtype 注册一套（或多套）loop，使得在“输入 dtype 为该类型”时能运行。

#### 4.6.1 ufunc loop 的注册框架

`ufuncs.h` 定义了：

- `template <typename Functor, typename OutType, typename... InTypes> struct UFunc`
- `template <typename Functor, typename OutType, typename OutType2, typename... InTypes> struct UFunc2`

它们把 C++ functor 适配成 NumPy ufunc loop 需要的签名：

- 输入：`char** args`（指向每个 operand 的数据指针）、`dimensions`（元素数）、`steps`（stride）
- 输出：逐元素读入 `InTypes...`，调用 `Functor()(…)`，写出 `OutType`（或两路输出的 `OutType/OutType2`）

注册过程由 `RegisterUFunc` 完成：

1. 从 `numpy` 模块通过名字拿到 ufunc 对象：`PyObject_GetAttrString(numpy, name)`
2. 校验 loop 的类型签名长度与 ufunc `nargs` 相符
3. 调用 `PyUFunc_RegisterLoopForType(ufunc, dtype_num, fn, types, nullptr)`

其中 `types` 是一个 int 数组，表示输入/输出 dtype 的 type number（例如 `[dtype_T, dtype_T, dtype_T]` 对应 `T,T->T` 的二元 ufunc）。

#### 4.6.2 自定义浮点注册了哪些 ufunc

`RegisterFloatUFuncs<T>` 覆盖面很大，基本包含：

- **算术**：add/subtract/multiply/divide/true_divide/floor_divide/power/remainder/fmod/divmod
- **初等函数**：exp/log/sqrt/cbrt/reciprocal 等
- **三角/双曲**：sin/cos/tan/arcsin/.../tanh/... 等
- **比较与逻辑**：equal/less/.../logical_and/.../logical_not
- **浮点性质**：isfinite/isinf/isnan/signbit/copysign/nextafter/spacing
- **拆分类**：modf、frexp、ldexp 等

实现上绝大多数都“提升到 float32 计算再回写”，而一些需要 bit-level 的（例如 `copysign`、`nextafter`、`spacing`、`signbit`）则在 `ufuncs.h` 中实现了更精细的位语义处理：

- `SignAndMagnitude`：抽取符号与幅度，特别处理 `*fnuz` 这类 “NaN 可能用 -0 表示” 的格式，以及 `e8m0` 这类无符号格式。
- `NextAfter`：按表示层的相邻编码推进/回退，并在非 IEEE 格式下对“NaN 代表值”的特殊情况做保护。
- `Spacing`：通过 nextafter 计算 ULP，并对无 inf/无 NaN 的类型在 max 处返回 0 或 NaN 等约定结果（测试 `testSpacing` 覆盖了这些边界）。

#### 4.6.3 窄整数注册的 ufunc 集合

`RegisterIntNUFuncs<T>` 目前覆盖：

- add/subtract/multiply
- floor_divide
- remainder

对更多整数 ufunc（bitwise 等）并未注册（因为 NumPy 自身对自定义整数 dtype 的完整支持还涉及更多假设/签名组合）。

---

### 4.7 对齐 NumPy 语义的若干细节

`ml_dtypes` 为了让行为尽量“像 NumPy”，在 arrfuncs/ufunc 层做了不少细节对齐，测试中也专门验证：

#### 4.7.1 `getitem` 返回 Python float / int，而不是自定义 scalar

在 `custom_float.h`：`NPyCustomFloat_GetItem` 返回 `PyFloat`；在 `intn_numpy.h`：`NPyIntN_GetItem` 返回 `PyLong`。

这意味着：

- `np.array([1], dtype=float8_e4m3)[0]` 返回 Python float（或 `np.float32` 标量？具体由 NumPy 的标量机制决定），不会返回 `ml_dtypes.float8_e4m3` 实例。
- 但 `np.array(1, dtype=float8_e4m3).item()` 在测试里验证会得到 Python float。

这样做的好处是：

- 与 NumPy 许多内置 dtype 的“getitem 返回 Python 数值”行为一致
- 避免在 Python 层频繁构造自定义标量对象（性能/复杂度）

同时，自定义标量类型依然存在，用于：显式构造、dtype.type、以及一些标量运算与比较。

#### 4.7.2 NaN 排序、argmax/argmin 的行为

`NPyCustomFloat_Compare`/`ArgMaxFunc`/`ArgMinFunc` 明确实现：

- 排序时 NaN 排到末尾（compare 中专门处理）
- `argmax/argmin` 在遇到 NaN 时遵循 NumPy 约定（例如遇到 NaN 可能提前停止）

测试 `custom_float_test.py` 对 NaN、多 NaN、±Inf 组合有回归用例。

#### 4.7.3 byteswap

`custom_float.h` 的 `CopySwap/CopySwapN`：

- 对 16-bit 类型（如 bfloat16）需要真正交换字节（`ByteSwap16`）
- 对 8-bit 类型（float8/mxfloat）byteswap 是 no-op

测试 `testByteSwap` 覆盖了 copy byteswap、inplace byteswap、double-swap 还原等。

---

## 5. 构建、发布与兼容性

### 5.1 构建系统与依赖

- Python packaging：`pyproject.toml` + `setup.py`（setuptools 扩展构建）
- 关键依赖：
  - 运行时：`numpy>=1.21.2`（按 Python 版本给出不同下限）
  - 构建时：`numpy~=2.0`（注释说明：为匹配 NumPy 2.0 的 ABI/构建策略）
- C++ 依赖：
  - Eigen：以 git submodule 方式放在 `third_party/eigen`（`setup.py` 中 include_dirs 引入）

### 5.2 编译选项

`setup.py` 中给出跨平台编译参数：

- 非 Windows：
  - `-std=c++17`
  - `-DEIGEN_MPL2_ONLY`（遵循 Eigen 的 MPL2-only 许可子集）
  - `-fvisibility=hidden`
  - `-ftrapping-math`：避免某些平台（Mac ARM）出现 NumPy 浮点异常状态误报（注释有解释）
- Windows：
  - `/std:c++17` 等

### 5.3 NumPy 2.0 ABI 兼容策略

核心兼容点集中在 dtype descriptor 的 proto/descriptor 分离与生命周期管理：

- `PyArray_DescrProto` 在 NumPy 1.x 与 2.x 的兼容宏处理
- 在注册 dtype 时既能满足 NumPy 1.x “保持 descriptor 指针存活”的假设，也能适配 NumPy 2.x “NumPy 管理 descriptor 生命周期”的新模型

### 5.4 Free-threading 与 GIL

`dtypes.cc` 的模块初始化末尾有：

```c
#ifdef Py_GIL_DISABLED
  PyUnstable_Module_SetGIL(m.get(), Py_MOD_GIL_NOT_USED);
#endif
```

这表明项目在设计上关注 Python free-threading（无 GIL）构建。与此同时：

- dtype 注册本身依赖 NumPy/Python C-API，通常仍需要在初始化时由解释器环境正确保护。
- `CHANGELOG 0.5.3` 提到移除了 `NPY_NEEDS_PYAPI` 标志，意图让数组操作更快，但也导致“旧版本 pickle 不兼容”这一取舍。

---

## 6. 测试策略（如何保证行为正确）

项目测试分为两类：

### 6.1 Python 测试（`ml_dtypes/tests/*.py`）

覆盖点包括：

- **标量语义**：构造、repr/str/hash、比较、基本算术（`custom_float_test.py` / `intn_test.py`）
- **NumPy 集成**：`np.dtype(name)`、`np.can_cast`、`astype`、ufunc 输出对齐（把输入先转到 float32 作为参考，再量化回 dtype）（`CustomFloatNumPyTest`）
- **finfo/iinfo**：字段一致性与边界值可表示性（`finfo_test.py` / `iinfo_test.py`）
- **多线程压力**：大量测试通过 `multi_threaded` 装饰器并行重复跑，以捕获潜在的线程不安全（特别是 dtype hash/descriptor 初始化时序问题）

### 6.2 C++ 测试（`ml_dtypes/tests/*.cc`）

覆盖点包括：

- `float8_test.cc`：float8 全空间（0..255）转换一致性、饱和/截断、double-rounding 纠错策略等
- `mxfloat_test.cc`：MX 类型的 numeric_limits、转换一致性、round-to-nearest-even 性质
- `intn_test.cc`：`intN` 的运算、constexpr、numeric_limits、以及在 Eigen device（CPU threads / GPU）上的 cast 行为

这些 C++ 测试主要验证“值类型实现层”的正确性与可移植性。

---

## 7. 如何新增一个 dtype（扩展指南）

如果要新增一种新类型（例如新的 float8 变体或新的 intN），“最小闭环”通常包括：

1. **实现值类型**
   - 如果是 float8/mxfloat：在 `ml_dtypes/include/float8.h` 或 `mxfloat.h` 中新增类型（或复用现有模板/traits）。
   - 如果是 intN：在 `intn.h` 增加别名与 numeric_limits（通常很简单）。

2. **定义 TypeDescriptor**
   - 在 `ml_dtypes/_src/dtypes.cc` 中新增 `TypeDescriptor<NewType>` 特化：
     - 名称、doc、kind/type/byteorder
     - 决定是否用 `'V'` 规避冲突，或用 `'f'/'i'/'u'` 走更“自然”的 NumPy 类别

3. **注册 dtype**
   - 在 `Initialize()` 中添加：
     - `RegisterFloatDtype<NewType>(numpy)` 或 `RegisterIntNDtype<NewType>(numpy)`

4. **注册必要的 cast**
   - 若希望与其他自定义类型互转，需要在 `dtypes.cc` 里追加 `RegisterTwoWayCustomCast`/`RegisterAllFloatCasts` 等逻辑（或新增更精细的策略）。
   - 同时更新 `RegisterCanCast` 的策略（看是否要声明 safe）。

5. **注册 ufunc loop**
   - 对浮点：在 `RegisterFloatUFuncs<T>` 里通常自动覆盖（因为它对任意 `T` 生成 loop）。
   - 但若新类型有特殊语义（无 NaN/无 Inf/无 sign bit），可能需要在 functor（如 signbit/copysign/nextafter/spacing）里补特殊分支。

6. **更新 Python 层 finfo/iinfo**
   - 浮点：在 `_finfo.py` 增加 dtype 到 `_finfo_type_map`，并定义对应的 finfo 构造函数（bits/eps/max/min/指数范围/最小正规与非正规等）。
   - 整数：在 `_iinfo.py` 增加分支。

7. **补测试**
   - 至少补：
     - dtype 字符串解析、astype 往返、can_cast、核心 ufunc（add/mul/isnan/isfinite/nextafter 等）与边界值。

---

## 8. 已知限制与“坑位”总结

- **sub-byte 整数不是 packed 表示**：`int2/int4` 以 byte 存储，不能节省内存；这是 NumPy stride 单位为 byte 的约束导致的工程折中。
- **kind='V' 影响类型推广**：为了避免 dtype 等价冲突，许多类型用 void kind，从而导致某些 NumPy 标量 promotion 行为不如内置浮点自然。
- **type char 冲突不可完全避免**：多扩展共存时可能存在 dtype.char 的潜在冲突风险。
- **很多运算通过 float32 实现**：正确性优先，性能一般；在大规模数值计算场景更建议在支持这些 dtype 的 ML 框架中进行原生计算。
- **pickle 兼容性随内部标志变化**：例如移除 `NPY_NEEDS_PYAPI` 可能导致旧版 pickled 值不兼容（见 `CHANGELOG 0.5.3`）。
- **E8M0（`float8_e8m0fnu`）语义特殊**：无符号、无零、无 Inf，且目前只与 BF16 双向注册 cast，这会影响它与其他 dtype 的互操作范围。

---

## 9. 参考与进一步阅读

- `README.md`：支持类型清单与格式规格概览
- `ml_dtypes/_src/custom_float.h` / `intn_numpy.h`：dtype 注册、arrfuncs、cast、ufunc 的核心实现
- `ml_dtypes/include/float8.h` / `mxfloat.h` / `intn.h`：数值格式与转换语义的权威实现
- `ml_dtypes/tests/*`：行为约束（尤其是 corner cases）最可靠的“可执行文档”

