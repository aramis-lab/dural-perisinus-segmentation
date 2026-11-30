from __future__ import annotations

import json

import click
from clinicadl.io.bids import BidsFileType


class BidsFileTypeParam(click.ParamType):
    def convert(self, value, param, ctx) -> BidsFileType:
        try:
            dict_ = json.loads(value)
            return BidsFileType(**dict_)
        except ValueError:
            self.fail(f"{value!r} is not a valid integer", param, ctx)


class SequenceBidsFileTypesParam(click.ParamType):
    name = "csv-list"

    def convert(self, value, param, ctx) -> tuple[BidsFileType, ...]:
        list_file_types = [s.strip() for s in value.split(";") if s.strip()]
        return tuple(BidsFileType(**json.loads(value)) for value in list_file_types)
