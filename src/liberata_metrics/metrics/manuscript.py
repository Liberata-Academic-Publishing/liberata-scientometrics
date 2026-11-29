from __future__ import annotations

import json
import pickle
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Literal, Optional

import pandas as pd
import numpy as np
from scipy.sparse import spmatrix


class Manuscript:
    """
    A single manuscript (paper) in the citation network.

    Holds bibliographic metadata, citation relationships (`cites` and
    `cited_by`), contributor share allocations, and topic/keyword tags.
    This is the core unit the `references` and `capital` matrices in this
    package are built from; instances are typically loaded from production
    data or built by the synthetic data generators.

    Parameters
    ----------
    id : str
        Unique identifier for the manuscript.
    abstract : str, optional
        Manuscript abstract text.
    academic_capital : float, optional
        Total academic capital accrued by this manuscript. Default is 0.0.
    cited_by : list of str, optional
        IDs of manuscripts that cite this one.
    cited_by_count : int, optional
        Number of manuscripts citing this one. Kept in sync by `add_cited_by`.
    cites : list of str, optional
        IDs of manuscripts this one cites.
    cites_count : int, optional
        Number of manuscripts this one cites. Kept in sync by `add_cites`.
    contributors : dict, optional
        Mapping of contributor ID to a dict of `name`, `role`, `shares`, and
        `confirm` for that contributor's involvement in this manuscript.
    created_at : datetime, optional
        Timestamp the manuscript record was created.
    d4_tag_id_list : list of str, optional
        IDs of D4 topic tags assigned to this manuscript.
    download_count : int, optional
        Number of times the manuscript has been downloaded.
    identifier : str, optional
        Primary external identifier (e.g. DOI).
    identifier_type : str, optional
        The scheme the `identifier` belongs to (e.g. "doi").
    identifiers : dict, optional
        Additional external identifiers keyed by scheme.
    is_open_access : bool, optional
        Whether the manuscript is open access.
    journal : dict, optional
        Journal metadata (e.g. name, ISSN).
    keywords : list of str, optional
        Keywords associated with the manuscript.
    language : str, optional
        Language the manuscript is written in.
    license : str, optional
        License under which the manuscript is published.
    oa_int_id : int, optional
        Internal OpenAlex integer identifier, if linked.
    pdf_url : str, optional
        URL to the manuscript PDF.
    primary_d4_tag_id : str, optional
        The manuscript's primary D4 topic tag ID.
    publication_type : str, optional
        Type of publication (e.g. "journal-article", "preprint").
    publication_year : str, optional
        Year of publication.
    retracted : bool, optional
        Whether the manuscript has been retracted.
    search_vector : str, optional
        Precomputed full-text search vector.
    shares_status : bool, optional
        Whether contributor shares have been finalized/confirmed.
    submission_date : datetime, optional
        Date the manuscript was submitted.
    submitter : str, optional
        Identifier of the submitting contributor.
    tex_file_url : str, optional
        URL to the manuscript's LaTeX source, if available.
    title : str, optional
        Manuscript title.
    topics : list of dict, optional
        Topic classifications assigned to the manuscript.
    updated_at : datetime, optional
        Timestamp the manuscript record was last updated.
    version_date : datetime, optional
        Date of this manuscript version.
    version_id : int, optional
        Version number of this manuscript record.
    """

    def __init__(
        self,
        id: str,
        abstract: str = "",
        academic_capital: float = 0.0,
        cited_by: Optional[List[str]] = None,
        cited_by_count: int = 0,
        cites: Optional[List[str]] = None,
        cites_count: int = 0,
        contributors: Optional[Dict[str, Dict[str, Any]]] = None,
        created_at: Optional[datetime] = None,
        d4_tag_id_list: Optional[List[str]] = None,
        download_count: int = 0,
        identifier: str = "",
        identifier_type: str = "",
        identifiers: Optional[Dict[str, Any]] = None,
        is_open_access: bool = False,
        journal: Optional[Dict[str, str]] = None,
        keywords: Optional[List[str]] = None,
        language: str = "",
        license: str = "",
        oa_int_id: Optional[int] = None,
        pdf_url: str = "",
        primary_d4_tag_id: str = "",
        publication_type: str = "",
        publication_year: str = "",
        retracted: bool = False,
        search_vector: str = "",
        shares_status: bool = False,
        submission_date: Optional[datetime] = None,
        submitter: str = "",
        tex_file_url: str = "",
        title: str = "",
        topics: Optional[List[Dict[str, Any]]] = None,
        updated_at: Optional[datetime] = None,
        version_date: Optional[datetime] = None,
        version_id: int = 0,
    ) -> None:
        """Initialize a Manuscript with the given attributes (see class docstring)."""
        self.id = id
        self.abstract = abstract
        self.academic_capital = academic_capital
        self.cited_by = cited_by if cited_by is not None else []
        self.cited_by_count = cited_by_count
        self.cites = cites if cites is not None else []
        self.cites_count = cites_count
        self.contributors = contributors if contributors is not None else {}
        self.created_at = created_at
        self.d4_tag_id_list = d4_tag_id_list if d4_tag_id_list is not None else []
        self.download_count = download_count
        self.identifier = identifier
        self.identifier_type = identifier_type
        self.identifiers = identifiers if identifiers is not None else {}
        self.is_open_access = is_open_access
        self.journal = journal if journal is not None else {}
        self.keywords = keywords if keywords is not None else []
        self.language = language
        self.license = license
        self.oa_int_id = oa_int_id
        self.pdf_url = pdf_url
        self.primary_d4_tag_id = primary_d4_tag_id
        self.publication_type = publication_type
        self.publication_year = publication_year
        self.retracted = retracted
        self.search_vector = search_vector
        self.shares_status = shares_status
        self.submission_date = submission_date
        self.submitter = submitter
        self.tex_file_url = tex_file_url
        self.title = title
        self.topics = topics if topics is not None else []
        self.updated_at = updated_at
        self.version_date = version_date
        self.version_id = version_id

    def touch(self) -> None:
        """Update `updated_at` to the current UTC time."""
        self.updated_at = datetime.now(datetime.UTC)

    def add_cited_by(self, manuscript_id: str) -> None:
        """
        Record that another manuscript cites this one.

        Parameters
        ----------
        manuscript_id : str
            ID of the citing manuscript. Ignored if already present in `cited_by`.
        """
        if manuscript_id not in self.cited_by:
            self.cited_by.append(manuscript_id)
            self.cited_by_count = len(self.cited_by)

    def add_cites(self, manuscript_id: str) -> None:
        """
        Record that this manuscript cites another manuscript.

        Parameters
        ----------
        manuscript_id : str
            ID of the cited manuscript. Ignored if already present in `cites`.
        """
        if manuscript_id not in self.cites:
            self.cites.append(manuscript_id)
            self.cites_count = len(self.cites)

    def add_contributor(
        self,
        contributor_id: str,
        name: str,
        role: Literal["author", "reviewer", "replicator"],
        shares: float,
        confirm: bool = False,
    ) -> None:
        """
        Add a contributor's share allocation to this manuscript.

        Parameters
        ----------
        contributor_id : str
            ID of the contributor. Must not already be present in `contributors`.
        name : str
            Contributor's display name.
        role : {"author", "reviewer", "replicator"}
            The contributor's role on this manuscript.
        shares : float
            The contributor's share allocation.
        confirm : bool, optional
            Whether the share allocation has been confirmed. Default is False.

        Raises
        ------
        AssertionError
            If `contributor_id` is already present in `contributors`.
        """
        assert contributor_id not in self.contributors
        self.contributors[contributor_id] = {
            "name": name,
            "role": role,
            "shares": shares,
            "confirm": confirm,
        }

    def add_d4(self, tag_id: str) -> None:
        """
        Add a D4 topic tag ID to this manuscript, if not already present.

        Parameters
        ----------
        tag_id : str
            The D4 tag ID to add.
        """
        if tag_id not in self.d4_tag_id_list:
            self.d4_tag_id_list.append(tag_id)

    def add_keyword(self, keyword: str) -> None:
        """
        Add a keyword to this manuscript, if not already present.

        Parameters
        ----------
        keyword : str
            The keyword to add.
        """
        if keyword not in self.keywords:
            self.keywords.append(keyword)

    def to_json(self) -> dict:
        """
        Serialize the manuscript to a JSON-compatible dictionary.

        Datetime fields are converted to ISO 8601 strings.

        Returns
        -------
        dict
            A dictionary of the manuscript's fields, safe to pass to `json.dump`.
        """
        def ifdatetime(v: Any) -> Any:

            #Need this because datatime isn't josn serializable
            if isinstance(v, datetime):
                return v.isoformat()
            return v

        return {k: ifdatetime(v) for k, v in self.__dict__.items()}

    def save_json(self, path: str | Path) -> None:
        """
        Save the manuscript to a JSON file.

        Parameters
        ----------
        path : str or Path
            Destination file path.
        """
        with open(path, "w", encoding="utf-8") as fh:
            json.dump(self.to_json(), fh, indent=2)

    def save_pickle(self, path: str | Path) -> None:
        """
        Save the manuscript to a pickle file.

        Parameters
        ----------
        path : str or Path
            Destination file path.
        """
        with open(path, "wb") as fh:
            pickle.dump(self, fh)

    def save_parquet(self, path: str | Path) -> None:
        """
        Save the manuscript to a single-row Parquet file.

        Parameters
        ----------
        path : str or Path
            Destination file path.
        """
        pd.DataFrame([self.to_json()]).to_parquet(path, index=False)

    @classmethod
    def load_json(cls, path: str | Path) -> "Manuscript":
        """
        Load a manuscript from a JSON file.

        Parameters
        ----------
        path : str or Path
            Path to a JSON file previously written by `save_json`.

        Returns
        -------
        Manuscript
            The reconstructed manuscript.
        """
        with open(path, "r", encoding="utf-8") as fh:
            data = json.load(fh)
        return cls(**data)

    @classmethod
    def load_pickle(cls, path: str | Path) -> "Manuscript":
        """
        Load a manuscript from a pickle file.

        Parameters
        ----------
        path : str or Path
            Path to a pickle file previously written by `save_pickle`.

        Returns
        -------
        Manuscript
            The reconstructed manuscript.
        """
        with open(path, "rb") as fh:
            return pickle.load(fh)

    @classmethod
    def load_parquet(cls, path: str | Path) -> "Manuscript":
        """
        Load a manuscript from a single-row Parquet file.

        Parameters
        ----------
        path : str or Path
            Path to a Parquet file previously written by `save_parquet`.

        Returns
        -------
        Manuscript
            The reconstructed manuscript.
        """
        import pandas as pd
        row = pd.read_parquet(path).iloc[0].to_dict()
        return cls(**row)


#Still need to make manuscript with embeddings, I'll make that after making tag class