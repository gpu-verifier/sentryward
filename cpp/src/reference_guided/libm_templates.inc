    // erf: erff (CUDA math library)
    {"erf", 1, R"LIBM(
Operation|f32|Absolute||$0
Constant|f32|1.00375843048095703125||
Operation|pred|Compare|unordered_true predicate=lt|#0`#1
Operation|pred|Compare|predicate=ge|#0`#1
Constant|f32|0.0000678481810609810054302215576171875||
Constant|f32|0.0000674986004014499485492706298828125||
Operation|f32|Select||#3`#4`#5
Operation|f32|Multiply||$0`$0
Operation|f32|Select||#3`#0`#7
Constant|f32|-0.0009299388038925826549530029296875||
Constant|f32|-0.0007647646707482635974884033203125||
Operation|f32|Select||#3`#9`#10
Operation|f32|Fma|rounding=nearest-even |#6`#8`#11
Constant|f32|0.00695422478020191192626953125||
Constant|f32|0.0051430170424282550811767578125||
Operation|f32|Select||#3`#13`#14
Operation|f32|Fma|rounding=nearest-even |#12`#8`#15
Constant|f32|-0.0375280044972896575927734375||
Constant|f32|-0.02682724408805370330810546875||
Operation|f32|Select||#3`#17`#18
Operation|f32|Fma|rounding=nearest-even |#16`#8`#19
Constant|f32|0.15668742358684539794921875||
Constant|f32|0.112828694283962249755859375||
Operation|f32|Select||#3`#21`#22
Operation|f32|Fma|rounding=nearest-even |#20`#8`#23
Constant|f32|0.914443194866180419921875||
Constant|f32|-0.3761255741119384765625||
Operation|f32|Select||#3`#25`#26
Operation|f32|Fma|rounding=nearest-even |#24`#8`#27
Constant|f32|0.628721892833709716796875||
Constant|f32|0.128379166126251220703125||
Operation|f32|Select||#3`#29`#30
Operation|f32|Fma|rounding=nearest-even |#28`#8`#31
Operation|f32|Fma|rounding=nearest-even |#32`$0`$0
Constant|f32|1||
Operation|f32|Absolute||#33
Operation|f32|Negate|ideal_arithmetic|#35
Operation|f32|Exp2|ideal_arithmetic|#36
Operation|f32|Negate|ideal_arithmetic|#37
Operation|f32|Add||#34`#38
Operation|f32|PtxCopySign|source=f32.f32 source_type=f32|$0`#39
Operation|f32|Select||#2`#33`#40
)LIBM"},
    // tanh: tanhf (CUDA math library)
    {"tanh", 1, R"LIBM(
Operation|f32|Absolute||$0
Constant|f32|0.60000002384185791015625||
Operation|pred|Compare|predicate=ge|#0`#1
Constant|f32|9.010913848876953125||
Operation|pred|Compare|predicate=ge|#0`#3
Constant|f32|1||
Constant|f32|2.8853900432586669921875||
Operation|f32|Multiply||#0`#6
Operation|f32|Exp2|ideal_arithmetic|#7
Operation|f32|Add||#8`#5
Operation|f32|Reciprocal|ideal_arithmetic|#9
Constant|f32|-2||
Operation|f32|Fma|rounding=nearest-even |#10`#11`#5
Operation|f32|Select||#4`#5`#12
Operation|f32|PtxCopySign|source=f32.f32 source_type=f32|$0`#13
Operation|f32|Multiply||$0`$0
Constant|f32|0.0157396830618381500244140625||
Constant|f32|-0.052303962409496307373046875||
Operation|f32|Fma|rounding=nearest-even |#15`#16`#17
Constant|f32|0.13315297663211822509765625||
Operation|f32|Fma|rounding=nearest-even |#18`#15`#19
Constant|f32|-0.3333276808261871337890625||
Operation|f32|Fma|rounding=nearest-even |#20`#15`#21
Constant|f32|0||
Operation|f32|Fma|rounding=nearest-even |#22`#15`#23
Operation|f32|Fma|rounding=nearest-even |#24`$0`$0
Operation|f32|Select||#2`#14`#25
)LIBM"},
    // asin: asinf (libdevice __nv_asinf, ftz)
    {"asin", 1, R"LIBM(
Operation|f32|Absolute|flush_to_zero |$0
Constant|f32|0.560000002384185791015625||
Operation|pred|Compare|predicate=gt|#0`#1
Constant|b32|1064232321||
Constant|b32|1071084779||
Constant|f32|1||
Operation|pred|Compare|predicate=eq|#0`#5
Constant|f32|0||
Constant|b32|1056964608||
Operation|f32|Negate|ideal_arithmetic|#0
Operation|f32|Fma|rounding=nearest-even flush_to_zero |#8=Bitcast(b32 -> f32)`#9`#8=Bitcast(b32 -> f32)
Operation|f32|PtxReciprocalSqrt|source=f32.approx.ftz.f32 source_type=f32|#10
Operation|f32|Multiply||#11`#10
Operation|f32|Negate|ideal_arithmetic|#12
Constant|f32|0.5||
Operation|f32|Multiply||#11`#14
Operation|f32|Fma|rounding=nearest-even flush_to_zero |#13`#15`#8=Bitcast(b32 -> f32)
Operation|f32|Fma|rounding=nearest-even flush_to_zero |#12`#16`#12
Operation|f32|Select||#6`#7`#17
Operation|f32|Select||#2`#18`#0
Operation|f32|Multiply||#19`#19
Constant|b32|1028510455||
Constant|b32|1016711831||
Operation|f32|Fma|rounding=nearest-even flush_to_zero |#21=Bitcast(b32 -> f32)`#20`#22=Bitcast(b32 -> f32)
Constant|b32|1027576040||
Operation|f32|Fma|rounding=nearest-even flush_to_zero |#23`#20`#24=Bitcast(b32 -> f32)
Constant|b32|1033452751||
Operation|f32|Fma|rounding=nearest-even flush_to_zero |#25`#20`#26=Bitcast(b32 -> f32)
Constant|b32|1042983940||
Operation|f32|Fma|rounding=nearest-even flush_to_zero |#27`#20`#28=Bitcast(b32 -> f32)
Operation|f32|Multiply||#20`#29
Operation|f32|Fma|rounding=nearest-even flush_to_zero |#30`#19`#19
Constant|f32|-2||
Operation|f32|Multiply||#31`#32
Operation|f32|Fma|rounding=nearest-even flush_to_zero |#3=Bitcast(b32 -> f32)`#4=Bitcast(b32 -> f32)`#33
Operation|f32|Select||#2`#34`#31
Operation|pred|Compare|predicate=unordered|#35`#35
Constant|b32|2147483648||
Operation|b32|BitAnd||$b`#37
Operation|b32|BitOr||#38`#35=Bitcast(f32 -> b32)
Operation|f32|Select||#36`#35`#39=Bitcast(b32 -> f32)
)LIBM"},
    // log: logf (CUDA math library), main path and inf/NaN guard (the zero guard is outside the template)
    {"log", 1, R"LIBM(
Constant|f32|0.000000000000000000000000000000000000011754943508222875079687365372222456778186655567720875215087517062784172594547271728515625||
Operation|pred|Compare|predicate=lt|$0`#0
Constant|f32|8388608||
Operation|f32|Multiply||$0`#2
Operation|f32|Select||#1`#3`$0
Constant|u32|2139095039||
Operation|pred|Compare|predicate=gt|#4=Bitcast(f32 -> u32)`#5
Constant|f32|inf||
Operation|f32|Fma|rounding=nearest-even |#4`#7`#7
Constant|s32|-1059760811||
Operation|s32|Add||#4=Bitcast(f32 -> s32)`#9
Constant|b32|4286578688||
Operation|b32|BitAnd||#10=Bitcast(s32 -> b32)`#11
Constant|f32|0.00000011920928955078125||
Constant|f32|-23||
Constant|f32|0||
Operation|f32|Select||#1`#14`#15
Operation|f32|Fma|rounding=nearest-even |#12=Bitcast(b32 -> s32); Convert rounding=nearest-even (s32 -> f32)`#13`#16
Constant|f32|0.693147182464599609375||
Operation|s32|Subtract||#4=Bitcast(f32 -> s32)`#12=Bitcast(b32 -> s32)
Constant|f32|-1||
Operation|f32|Add||#19=Bitcast(s32 -> f32)`#20
Constant|f32|-0.13018856942653656005859375||
Constant|f32|0.1408461034297943115234375||
Operation|f32|Fma|rounding=nearest-even |#21`#22`#23
Constant|f32|-0.1214862763881683349609375||
Operation|f32|Fma|rounding=nearest-even |#24`#21`#25
Constant|f32|0.13980610668659210205078125||
Operation|f32|Fma|rounding=nearest-even |#26`#21`#27
Constant|f32|-0.16684235632419586181640625||
Operation|f32|Fma|rounding=nearest-even |#28`#21`#29
Constant|f32|0.20012299716472625732421875||
Operation|f32|Fma|rounding=nearest-even |#30`#21`#31
Constant|f32|-0.2499966919422149658203125||
Operation|f32|Fma|rounding=nearest-even |#32`#21`#33
Constant|f32|0.3333318233489990234375||
Operation|f32|Fma|rounding=nearest-even |#34`#21`#35
Constant|f32|-0.5||
Operation|f32|Fma|rounding=nearest-even |#36`#21`#37
Operation|f32|Multiply||#21`#38
Operation|f32|Fma|rounding=nearest-even |#39`#21`#21
Operation|f32|Fma|rounding=nearest-even |#17`#18`#40
Operation|f32|Select||#6`#8`#41
)LIBM"},
    // log: logf (libdevice __nv_logf, ftz; constants as b32 bit patterns, inf/NaN guard as lt 0x7f800000)
    // (the zero guard is outside the template, as above)
    {"log", 1, R"LIBM(
Constant|f32|0.000000000000000000000000000000000000011754943508222875079687365372222456778186655567720875215087517062784172594547271728515625||
Operation|pred|Compare|predicate=lt|$0`#0
Constant|f32|8388608||
Operation|f32|Multiply||$0`#2
Operation|f32|Select||#1`#3`$0
Constant|u32|2139095040||
Operation|pred|Compare|predicate=lt|#4=Bitcast(f32 -> u32)`#5
Constant|s32|-1059760811||
Operation|s32|Add||#4=Bitcast(f32 -> s32)`#7
Constant|b32|4286578688||
Operation|b32|BitAnd||#8=Bitcast(s32 -> b32)`#9
Constant|b32|872415232||
Constant|f32|-23||
Constant|f32|0||
Operation|f32|Select||#1`#12`#13
Operation|f32|Fma|rounding=nearest-even flush_to_zero |#10=Bitcast(b32 -> s32); Convert rounding=nearest-even (s32 -> f32)`#11=Bitcast(b32 -> f32)`#14
Constant|b32|1060205080||
Operation|s32|Subtract||#4=Bitcast(f32 -> s32)`#10=Bitcast(b32 -> s32)
Constant|f32|-1||
Operation|f32|Add||#17=Bitcast(s32 -> f32)`#18
Constant|b32|3188019239||
Constant|b32|1041250806||
Operation|f32|Fma|rounding=nearest-even flush_to_zero |#20=Bitcast(b32 -> f32)`#19`#21=Bitcast(b32 -> f32)
Constant|b32|3187199436||
Operation|f32|Fma|rounding=nearest-even flush_to_zero |#22`#19`#23=Bitcast(b32 -> f32)
Constant|b32|1041181013||
Operation|f32|Fma|rounding=nearest-even flush_to_zero |#24`#19`#25=Bitcast(b32 -> f32)
Constant|b32|3190479033||
Operation|f32|Fma|rounding=nearest-even flush_to_zero |#26`#19`#27=Bitcast(b32 -> f32)
Constant|b32|1045228811||
Operation|f32|Fma|rounding=nearest-even flush_to_zero |#28`#19`#29=Bitcast(b32 -> f32)
Constant|b32|3196059426||
Operation|f32|Fma|rounding=nearest-even flush_to_zero |#30`#19`#31=Bitcast(b32 -> f32)
Constant|b32|1051372152||
Operation|f32|Fma|rounding=nearest-even flush_to_zero |#32`#19`#33=Bitcast(b32 -> f32)
Constant|b32|3204448256||
Operation|f32|Fma|rounding=nearest-even flush_to_zero |#34`#19`#35=Bitcast(b32 -> f32)
Operation|f32|Multiply||#19`#36
Operation|f32|Fma|rounding=nearest-even flush_to_zero |#37`#19`#19
Operation|f32|Fma|rounding=nearest-even flush_to_zero |#15`#16=Bitcast(b32 -> f32)`#38
Constant|b32|2139095040||
Operation|f32|Fma|rounding=nearest-even flush_to_zero |#4`#40=Bitcast(b32 -> f32)`#40=Bitcast(b32 -> f32)
Operation|f32|Select||#6`#39`#41
)LIBM"},
    // log2: log2f (CUDA math library)
    {"log2", 1, R"LIBM(
Constant|f32|0.000000000000000000000000000000000000011754943508222875079687365372222456778186655567720875215087517062784172594547271728515625||
Operation|pred|Compare|predicate=lt|$0`#0
Constant|f32|8388608||
Operation|f32|Multiply||$0`#2
Operation|f32|Select||#1`#3`$0
Constant|f32|0||
Operation|pred|Compare|predicate=eq|#4`#5
Constant|f32|-inf||
Constant|u32|2139095039||
Operation|pred|Compare|predicate=gt|#4=Bitcast(f32 -> u32)`#8
Constant|f32|inf||
Operation|f32|Fma|rounding=nearest-even |#4`#10`#10
Constant|s32|-1060439283||
Operation|s32|Add||#4=Bitcast(f32 -> s32)`#12
Constant|b32|4286578688||
Operation|b32|BitAnd||#13=Bitcast(s32 -> b32)`#14
Operation|s32|Subtract||#4=Bitcast(f32 -> s32)`#15=Bitcast(b32 -> s32)
Constant|f32|-1||
Operation|f32|Add||#16=Bitcast(s32 -> f32)`#17
Constant|f32|1.44269502162933349609375||
Constant|f32|0.097020141780376434326171875||
Constant|f32|-0.1684539318084716796875||
Operation|f32|Fma|rounding=nearest-even |#18`#20`#21
Constant|f32|0.1716887056827545166015625||
Operation|f32|Fma|rounding=nearest-even |#22`#18`#23
Constant|f32|-0.17900948226451873779296875||
Operation|f32|Fma|rounding=nearest-even |#24`#18`#25
Constant|f32|0.205123722553253173828125||
Operation|f32|Fma|rounding=nearest-even |#26`#18`#27
Constant|f32|-0.24046532809734344482421875||
Operation|f32|Fma|rounding=nearest-even |#28`#18`#29
Constant|f32|0.2885711491107940673828125||
Operation|f32|Fma|rounding=nearest-even |#30`#18`#31
Constant|f32|-0.3606741726398468017578125||
Operation|f32|Fma|rounding=nearest-even |#32`#18`#33
Constant|f32|0.480898201465606689453125||
Operation|f32|Fma|rounding=nearest-even |#34`#18`#35
Constant|f32|-0.721347510814666748046875||
Operation|f32|Fma|rounding=nearest-even |#36`#18`#37
Operation|f32|Multiply||#18`#38
Operation|f32|Multiply||#18`#39
Operation|f32|Fma|rounding=nearest-even |#18`#19`#40
Constant|f32|0.00000011920928955078125||
Constant|f32|-23||
Operation|f32|Select||#1`#43`#5
Operation|f32|Fma|rounding=nearest-even |#15=Bitcast(b32 -> s32); Convert rounding=nearest-even (s32 -> f32)`#42`#44
Operation|f32|Add||#41`#45
Operation|f32|Select||#9`#11`#46
Operation|f32|Select||#6`#7`#47
)LIBM"},
    // log1p: log1pf (CUDA math library, ftz)
    {"log1p", 1, R"LIBM(
Constant|u32|2139095040||
Operation|pred|Compare|predicate=lt|$0=Bitcast(f32 -> u32)`#0
Constant|f32|1||
Operation|f32|Add||$0`#2
Constant|s32|-1061158912||
Operation|s32|Add||#3=Bitcast(f32 -> s32)`#4
Constant|b32|4286578688||
Operation|b32|BitAnd||#5=Bitcast(s32 -> b32)`#6
Constant|f32|0.00000011920928955078125||
Operation|f32|Multiply||#7=Bitcast(b32 -> s32); Convert rounding=nearest-even (s32 -> f32)`#8
Constant|f32|0.693147182464599609375||
Operation|s32|Subtract||$0=Bitcast(f32 -> s32)`#7=Bitcast(b32 -> s32)
Constant|s32|1082130432||
Operation|s32|Subtract||#12`#7=Bitcast(b32 -> s32)
Constant|f32|0.25||
Constant|f32|-1||
Operation|f32|Fma|rounding=nearest-even flush_to_zero |#13=Bitcast(s32 -> f32)`#14`#15
Operation|f32|Add||#11=Bitcast(s32 -> f32)`#16
Constant|f32|-0.0453486144542694091796875||
Constant|f32|0.10546888411045074462890625||
Operation|f32|Fma|rounding=nearest-even flush_to_zero |#17`#18`#19
Constant|f32|-0.132297039031982421875||
Operation|f32|Fma|rounding=nearest-even flush_to_zero |#20`#17`#21
Constant|f32|0.14491446316242218017578125||
Operation|f32|Fma|rounding=nearest-even flush_to_zero |#22`#17`#23
Constant|f32|-0.16641564667224884033203125||
Operation|f32|Fma|rounding=nearest-even flush_to_zero |#24`#17`#25
Constant|f32|0.1998886764049530029296875||
Operation|f32|Fma|rounding=nearest-even flush_to_zero |#26`#17`#27
Constant|f32|-0.250001966953277587890625||
Operation|f32|Fma|rounding=nearest-even flush_to_zero |#28`#17`#29
Constant|f32|0.333335101604461669921875||
Operation|f32|Fma|rounding=nearest-even flush_to_zero |#30`#17`#31
Constant|f32|-0.5||
Operation|f32|Fma|rounding=nearest-even flush_to_zero |#32`#17`#33
Operation|f32|Multiply||#17`#34
Operation|f32|Fma|rounding=nearest-even flush_to_zero |#35`#17`#17
Operation|f32|Fma|rounding=nearest-even flush_to_zero |#9`#10`#36
Constant|f32|0||
Operation|pred|Compare|flush_to_zero predicate=eq|$0`#38
Constant|f32|-0||
Constant|s32|-1082130432||
Operation|pred|Compare|predicate=gt|$0=Bitcast(f32 -> s32)`#41
Constant|f32|inf||
Operation|f32|Fma|rounding=nearest-even flush_to_zero |$0`#43`#43
Operation|f32|Select||#42`#44`#37
Operation|f32|Select||#39`#40`#45
Operation|f32|Select||#1`#37`#46
)LIBM"},
    // rsqrt: frsqrt_rn (CUDA math library, ftz)
    {"rsqrt", 1, R"LIBM(
Constant|b32|4286578688||
Operation|s32|Add||$0=Bitcast(f32 -> s32)`#0=Bitcast(b32 -> s32)
Constant|u32|2130706431||
Operation|pred|Compare|predicate=gt|#1=Bitcast(s32 -> u32)`#2
Operation|f32|PtxReciprocalSqrt|source=f32.approx.ftz.f32 source_type=f32|$0
Constant|b32|16777215||
Operation|b32|BitAnd||$0=Bitcast(f32 -> b32)`#5
Constant|b32|1056964608||
Operation|b32|BitOr||#6`#7
Operation|s32|Subtract||#8=Bitcast(b32 -> s32)`$0=Bitcast(f32 -> s32)
Constant|b32|1||
Operation|s32|ShiftRight||#9`#10=Bitcast(b32 -> u32)
Operation|f32|PtxReciprocalSqrt|source=f32.approx.ftz.f32 source_type=f32|#8=Bitcast(b32 -> f32)
Operation|f32|Multiply||#12`#12
Operation|f32|Negate|ideal_arithmetic|#13
Operation|f32|Fma|rounding=nearest-even flush_to_zero |#12`#12`#14
Operation|f32|Negate|ideal_arithmetic|#8=Bitcast(b32 -> f32)
Constant|b32|1065353216||
Operation|f32|Fma|rounding=nearest-even flush_to_zero |#13`#16`#17=Bitcast(b32 -> f32)
Operation|f32|Fma|rounding=nearest-even flush_to_zero |#15`#16`#18
Constant|b32|1052770304||
Operation|f32|Fma|rounding=nearest-even flush_to_zero |#19`#20=Bitcast(b32 -> f32)`#7=Bitcast(b32 -> f32)
Operation|f32|Multiply||#12`#19
Operation|f32|Fma|rounding=nearest-even flush_to_zero |#21`#22`#12
Operation|s32|Add||#11`#23=Bitcast(f32 -> s32)
Operation|f32|Select||#3`#4`#24=Bitcast(s32 -> f32)
)LIBM"},
