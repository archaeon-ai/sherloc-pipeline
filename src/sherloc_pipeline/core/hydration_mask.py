#: Names under which the masks and the not-measured channels are stored in ``cosmic_ray_masks``.
MASK_METHOD = "hydration_mask_v1"
NOT_MEASURED_METHOD = "hydration_not_measured_v1"
#: Rows of these methods are no despike masks: whoever reads "the" mask of a spectrum must not get one.
HYDRATION_METHODS = (MASK_METHOD, NOT_MEASURED_METHOD)
