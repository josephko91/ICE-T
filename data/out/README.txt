ICE-T dataset files
===================

Aircraft environmental (thermodynamic) data from 15 field campaigns, joined to
Cloud Particle Imager (CPI) ice-crystal images and their self-supervised
(SSL model v3) embeddings. All times are UTC. Units: temperature in deg C,
pressure in hPa, altitude in m, water vapor mixing ratio (qv) in g/kg of dry air,
Si and Sw (ice and liquid supersaturation) dimensionless. Every join between
instruments, and between images and environmental data, is an exact match on
the whole second; no values are interpolated or borrowed from neighboring
seconds.

combined_env_data_L0.parquet
    L0. Every whole second where any instrument in a campaign reported
    anything (union of all instrument timestamps). 15 campaigns, 4,572,601 rows.
    Columns: Timestamp, Tair_C, P_hPa, Si, qv, Sw, Lat, Lon, Alt_m, Campaign,
    source_file, the per-instrument Si_<instrument> / qv_<instrument> columns,
    and where available wind components (Wind_U_ms, Wind_V_ms, Wind_W_ms) and
    eddy dissipation rate (EDR_m23s1, m^(2/3) s^-1). A second with no reading
    from an instrument is NaN for that instrument's columns.

combined_env_data_L1.parquet
    L1. One row per CPI particle image (2,997,443 rows), joined to the L0
    record of the second it was taken. Images taken in the same second each
    get their own row with that second's environmental data repeated.
    12 campaigns: OLYMPEX, POSIDON and ESCAPE have no CPI imagery.
    Image columns:
      cpi_filename      original CPI image filename
      campaign_file_id  unique image key, "<CAMPAIGN>/<filename>"; the same key
                        as in the image store below
      cls_features      SSL model v3 embedding, 384 float32 values per image
      head_features     SSL model v3 projection-head embedding, 64 float32
                        values per image
    The embeddings are bit-identical to the original model output. ~5.0 GB,
    mostly the embedding columns: read only the columns you need.

combined_env_data_L2.parquet
    L2. The L1 rows that have every core variable present (Tair_C, P_hPa, Si,
    qv, Lat, Lon, Alt_m): 1,828,034 rows, 11 campaigns (MPACE has no water
    vapor instrument, so no rows). Same columns as L1, including the
    embeddings. ~3.1 GB.

combined_env_data_L1_cocpit.parquet
    L1 (2,997,443 rows, same rows and order) plus the COCPIT v1.4.0 particle
    features (size, geometry, habit classification), matched on cpi_filename.
    About 30% of rows have a matched feature row; the rest are NaN in the
    feature columns. Carries campaign_file_id and the cls_features /
    head_features embeddings (the last two columns), identical to L1. ~5.1 GB:
    read only the columns you need.

combined_env_data_L2_cocpit.parquet
    The same COCPIT features and embedding columns for the L2 rows
    (1,828,034 rows). ~3.1 GB.

cpi_gray256_v1.4.0.zarr.zip
    CPI image store: all 3,200,351 CPI particle images from the 12 CPI
    campaigns, one per row, as 256x256 grayscale arrays. Every L1 and L2
    image has its pixels here, found by its campaign_file_id. 41.4 GB.

    Format: a Zarr (format version 2) group, zipped without compression (the
    image chunks are already compressed). Zarr libraries open the .zip
    directly; it does not need to be extracted. Contents:

      images            uint8 array (3200351, 256, 256): the pixels, stored
                        in chunks of 64 images, Delta + Zstd (level 10)
                        compressed. Row i is image i.
      campaign_file_id  string array (3200351,): the key of each row, unique
      archive_row       int64 array (3200351,): the row of the image in the
                        original SSL model v3 embedding archive (0..N-1,
                        same order)
      valid             bool array (3200351,): True if the source image was
                        read; True for every row
      image_index.parquet   table of campaign_file_id, zarr_index (row in the
                        store) and archive_row, for looking up rows by key
      .zattrs           metadata: preprocessing, counts, codec, software
                        versions, build date

    Preprocessing: each original CPI v1.4.0 single-particle image (RGB,
    1000x1000 pixels) was resized to 256x256 with bicubic resampling and
    converted to 8-bit grayscale. This is the exact input preparation used to
    train SSL model v3. Pixel values are 0-255 and not normalized. (The model
    additionally resizes to 224x224, center-crops and normalizes with mean
    0.3318 and std 0.2567 at load time; those steps are not applied here.)

    Images per campaign: CRYSTAL_FACE_UND 1,617,826; ISDAC 505,812;
    ARM 295,703; MC3E 187,558; ATTREX 129,128; AIRS_II 92,201;
    MIDCIX 90,761; MACPEX 80,240; CRYSTAL_FACE_NASA 78,152; ICE_L 46,236;
    IPHEX 40,692; MPACE 36,042.

    Validation: no image failed to read. 2,424 images (202 per campaign) were
    re-processed from the original files and matched the stored pixels
    exactly. One original ICE_L image (2007_1116_191702_830_43.png) has no
    embedding and is not included.

image_index.parquet (inside the zip file)
    the key-to-row index

per_campaign.csv
    the per-campaign count of images