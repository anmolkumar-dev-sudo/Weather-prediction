def average_rainfall_mm(readings: list[float | None]) -> float | None:
    """Average daily rainfall in mm, counting dry days and skipping missing days.

    Return None if there are no recorded days.
    """
    recorded = [value for value in readings if value is not None]
    if not recorded:
        return None
    return sum(recorded) / len(recorded)
