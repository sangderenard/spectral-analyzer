# Colorimetry data

`CIE_xyz_1931_2deg.csv`: CIE 1931 2° standard observer colour-matching functions, 360-830 nm
at 1 nm, columns wavelength, x̄, ȳ, z̄. Unmodified.

- Source: CIE (2019), CIE 1931 colour-matching functions, 2 degree observer (data table),
  International Commission on Illumination, DOI 10.25039/CIE.DS.xvudnb9b,
  https://files.cie.co.at/Publications-datasets/CIE_xyz_1931_2deg.csv
- Licence: CC BY-SA 4.0.
- SHA-256: fa663e3535a7e0763a745993a1f0a192eb0275ac46ad2d1befd7626841e713c1
  (checked when loaded by `material_db.cie_1931_2deg`; the same hash is quoted in
  `camera_designer/marble_color_profile.py`).

`CIE_std_illum_D65.csv`: CIE standard illuminant D65, 300-830 nm at 1 nm, relative spectral
power normalised to 100 at 560 nm. Unmodified.

- Source: CIE (2022), CIE standard illuminant D65 (data table), International Commission on
  Illumination, https://files.cie.co.at/Publications-datasets/CIE_std_illum_D65.csv
- Licence: CC BY-SA 4.0.
- SHA-256: e76f210bffff3d552ef7113025da5f325d5dfec200dd4b878b1a2f3a507032cb
  (checked when loaded by `camera_designer.spectral_upsampling`). Integrates to
  xy (0.31273, 0.32902).

The colour-matching table is the colour-matching authority. Do not replace it with a fitted approximation.
