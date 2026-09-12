# LTC lookup tables

These two 64 × 64 RGBA16F DDS textures contain the isotropic GGX fit used by
Myth's rectangular area lights. They are copied byte-for-byte from
[selfshadow/ltc_code](https://github.com/selfshadow/ltc_code/tree/31e5e96b54f98f33098f8503003119ba2231a1c6/fit/results)
at commit `31e5e96b54f98f33098f8503003119ba2231a1c6`.

- `ltc_1.dds`: inverse transformation matrix coefficients.
- `ltc_2.dds`: magnitude and Schlick Fresnel coefficients; unused channels retain
  the original reference data.

Texture coordinates are `(roughness, sqrt(1 - NdotV)) * 63/64 + 0.5/64`.
The renderer interleaves the uncompressed pixels after the 128-byte DDS headers
into one 64 KiB uniform buffer. Each `vec4<u32>` entry contains the two matrix
words followed by the two amplitude words, all packed half floats. The shader
unpacks the coefficients and performs bilinear interpolation. This keeps the
existing material texture budget unchanged, including on minimum-limit WebGPU
adapters. The DDS files retain their original byte representation.

SHA-256:

```text
6aa389c6c0403a408cf6bb23dcdc543ad3e97f0fdc49e60f034b6a85682ee18d  ltc_1.dds
2ff4f03b10d73e25985216d73a58aa57375f0c775dee0e1bde075d44e2b07200  ltc_2.dds
```

Reference: Eric Heitz, Jonathan Dupuy, Stephen Hill and David Neubelt.
*Real-Time Polygonal-Light Shading with Linearly Transformed Cosines.*
ACM Transactions on Graphics (Proceedings of ACM SIGGRAPH 2016), 35(4).
[Project and paper](https://eheitzresearch.wordpress.com/415-2/).

See [LICENSE.txt](LICENSE.txt) for the copyright notice, redistribution
conditions, and disclaimer. Retain that notice with binary distributions.
