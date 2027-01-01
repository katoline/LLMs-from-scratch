# より効率的なマルチヘッドアテンションの実装

- [mha-implementations.ipynb](mha-implementations.ipynb) には、マルチヘッドアテンションのさまざまな実装が含まれており、比較しています



### まとめ

下の図は性能ベンチマークをまとめたものです（値が小さいほど高性能です）。


&nbsp;
#### 順伝播のみ

<a href="mha-implementations.ipynb"><img src="https://sebastianraschka.com/images/LLMs-from-scratch-images/bonus/mha-benchmark/1_forward-only.webp?1" width="500px"></a>

&nbsp;
#### 順伝播と逆伝播

<a href="mha-implementations.ipynb"><img src="https://sebastianraschka.com/images/LLMs-from-scratch-images/bonus/mha-benchmark/2_forward-and-backward.webp?1" width="500px"></a>

&nbsp;
#### コンパイル後の順伝播と逆伝播

<a href="mha-implementations.ipynb"><img src="https://sebastianraschka.com/images/LLMs-from-scratch-images/bonus/mha-benchmark/3_forward-and-backward-compiled.webp?1" width="500px"></a>
