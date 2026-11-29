from __future__ import annotations
from .manuscript import Manuscript

import json
import pickle
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd


class Contributor:
    """
    A researcher who contributes to manuscripts and accrues academic capital.

    Tracks identity/profile information (name, email, ORCID, institution),
    peer-review participation counts, and the manuscripts the contributor
    has been credited on. Instances are typically loaded from production
    data (e.g. via Supabase) or built by the synthetic data generators, then
    used as inputs to portfolio and market metrics.

    Parameters
    ----------
    id : str
        Unique identifier for the contributor.
    academic_capital : float, optional
        Total academic capital accrued across all manuscripts. Default is 0.0.
    biography : str, optional
        Free-text biography.
    created_at : datetime, optional
        Timestamp the contributor record was created.
    email : str, optional
        Contact email address.
    identifiers : dict, optional
        Mapping of external identifier systems (e.g. institutional IDs) to values.
    institution : str, optional
        Primary institutional affiliation.
    keywords : list of str, optional
        Research area keywords associated with the contributor.
    last_login_at : datetime, optional
        Timestamp of the contributor's last login.
    manuscript_id_list : list of str, optional
        IDs of manuscripts this contributor has contributed to.
    name : str, optional
        Display name.
    oa_int_id : int, optional
        Internal OpenAlex integer identifier, if linked.
    orcid_data : dict, optional
        Raw ORCID profile data.
    orcid_id : str, optional
        ORCID identifier.
    reviews_attempted : int, optional
        Number of peer reviews attempted.
    reviews_completed : int, optional
        Number of peer reviews completed.
    reviews_timed_out : int, optional
        Number of peer reviews that timed out without completion.
    updated_at : datetime, optional
        Timestamp the contributor record was last updated.
    """

    def __init__(
        self,
        id: str,
        academic_capital: float = 0.0,
        biography: str = "",
        created_at: Optional[datetime] = None,
        email: str = "",
        identifiers: Optional[Dict[str, Any]] = None,
        institution: str = "",
        keywords: Optional[List[str]] = None,
        last_login_at: Optional[datetime] = None,
        manuscript_id_list: Optional[List[str]] = None,
        name: str = "",
        oa_int_id: Optional[int] = None,
        orcid_data: Optional[Dict[str, Any]] = None,
        orcid_id: str = "",
        reviews_attempted: int = 0,
        reviews_completed: int = 0,
        reviews_timed_out: int = 0,
        updated_at: Optional[datetime] = None,
    ) -> None:
        """Initialize a Contributor with the given attributes (see class docstring)."""
        self.id = id
        self.academic_capital = academic_capital
        self.biography = biography
        self.created_at = created_at
        self.email = email
        self.identifiers = identifiers if identifiers is not None else {}
        self.institution = institution
        self.keywords = keywords if keywords is not None else []
        self.last_login_at = last_login_at
        self.manuscript_id_list = manuscript_id_list if manuscript_id_list is not None else []
        self.manuscripts: List["Manuscript"] = []
        self.name = name
        self.oa_int_id = oa_int_id
        self.orcid_data = orcid_data if orcid_data is not None else {}
        self.orcid_id = orcid_id
        self.reviews_attempted = reviews_attempted
        self.reviews_completed = reviews_completed
        self.reviews_timed_out = reviews_timed_out
        self.updated_at = updated_at

    def add_manuscript(self, manuscript: "Manuscript") -> None:
        """
        Associate a manuscript with this contributor.

        Parameters
        ----------
        manuscript : Manuscript
            The manuscript to add. Ignored if its ID is already present in
            `manuscript_id_list`.
        """
        if manuscript.id not in self.manuscript_id_list:
            self.manuscripts.append(manuscript)
            self.manuscript_id_list.append(manuscript.id)

    def to_json(self) -> dict:
        """
        Serialize the contributor to a JSON-compatible dictionary.

        Datetime fields are converted to ISO 8601 strings. The `manuscripts`
        attribute is excluded since it holds `Manuscript` objects rather than
        JSON-serializable data.

        Returns
        -------
        dict
            A dictionary of the contributor's fields, safe to pass to `json.dump`.
        """
        def ifdatetime(v: Any) -> Any:
            if isinstance(v, datetime):
                return v.isoformat()
            return v

        #Can't add the datetime directly since it is not json serializable
        d = {k: ifdatetime(v) for k, v in self.__dict__.items() if k != "manuscripts"}
        return d

    def save_parquet(self, path: str | Path) -> None:
        """
        Save the contributor to a single-row Parquet file.

        Parameters
        ----------
        path : str or Path
            Destination file path.
        """
        pd.DataFrame([self.to_json()]).to_parquet(path, index=False)

    @classmethod
    def load_json(cls, path: str | Path) -> "Contributor":
        """
        Load a contributor from a JSON file.

        Parameters
        ----------
        path : str or Path
            Path to a JSON file previously written by `to_json`.

        Returns
        -------
        Contributor
            The reconstructed contributor.
        """
        with open(path, "r", encoding="utf-8") as fh:
            data = json.load(fh)
        return cls(**data)

    @classmethod
    def load_parquet(cls, path: str | Path) -> "Contributor":
        """
        Load a contributor from a single-row Parquet file.

        Parameters
        ----------
        path : str or Path
            Path to a Parquet file previously written by `save_parquet`.

        Returns
        -------
        Contributor
            The reconstructed contributor.
        """
        import pandas as pd
        row = pd.read_parquet(path).iloc[0].to_dict()
        return cls(**row)