from __future__ import annotations

import sqlite3
from pathlib import Path

import pytest

from bird_agent.agent import Agent
from bird_agent.config import AgentConfig
from bird_agent.dbdocs import build_column_docs
from bird_agent.embed import HashingEmbedder
from bird_agent.linker import SchemaLinker, candidate_phrases
from bird_agent.schema import render_annotated
from bird_agent.sql_items import sql_items
from tests.fakes import FakeLLM


@pytest.fixture
def school_db(tmp_path: Path) -> Path:
    """Two joined tables without a declared FK on the shared id, plus BIRD-style CSV docs."""
    root = tmp_path / "school"
    (root / "database_description").mkdir(parents=True)
    db = root / "school.sqlite"
    with sqlite3.connect(db) as conn:
        conn.executescript(
            """
            CREATE TABLE schools (ID INTEGER PRIMARY KEY, Name TEXT, County TEXT,
                                  FundingType TEXT, OpenDate DATE);
            CREATE TABLE scores (ID INTEGER, AvgMath REAL, AvgRead REAL, Year INTEGER);
            CREATE TABLE staff (StaffNo INTEGER PRIMARY KEY, SchoolID INTEGER, Salary REAL,
                                FOREIGN KEY (SchoolID) REFERENCES schools(ID));
            INSERT INTO schools VALUES (1,'Oak','Alameda','Directly funded','2001-01-01'),
                                       (2,'Elm','Stanislaus','Locally funded','1999-05-01');
            INSERT INTO scores VALUES (1, 510.5, 480.0, 2014), (2, 450.0, 470.0, 2014);
            INSERT INTO staff VALUES (10, 1, 50000), (11, 2, 52000);
            """
        )
    # One CSV in cp1252 with a BOM-less header and odd column-name case, as in real BIRD data.
    (root / "database_description" / "schools.csv").write_bytes(
        (
            "original_column_name,column_name,column_description,data_format,value_description\n"
            "id,school id,,integer,\n"
            "name,,The school name \u2013 official,text,\n"
            "County,county name,County of the school,text,\n"
            "FundingType,funding type,Charter funding type,text,Directly funded or Locally funded\n"
            "OpenDate,open date,Date the school opened,date,\n"
        ).encode("cp1252")
    )
    (root / "database_description" / "scores.csv").write_text(
        "\ufefforiginal_column_name,column_name,column_description,data_format,value_description\n"
        "AvgMath,average math score,Average SAT math score,real,\n",
        encoding="utf-8",
    )
    return db


def schema_of(db: Path) -> dict[str, set[str]]:
    out: dict[str, set[str]] = {}
    for d in build_column_docs(db, db.parent / "database_description"):
        out.setdefault(d.table.lower(), set()).add(d.column.lower())
    return out


# ---------------------------------------------------------------- sql_items (gold side of recall)


def test_sql_items_resolves_aliases_and_unqualified_columns(school_db: Path) -> None:
    sql = (
        "SELECT T1.Name, AvgMath FROM schools AS T1 JOIN scores AS T2 ON T1.ID = T2.ID "
        "WHERE T1.County = 'Alameda'"
    )
    items = sql_items(sql, schema_of(school_db))
    assert items.parsed
    assert items.tables == {"schools", "scores"}
    assert items.columns == {
        "schools.name",
        "schools.id",
        "schools.county",
        "scores.id",
        "scores.avgmath",
    }


def test_sql_items_subquery_and_backticks(school_db: Path) -> None:
    sql = "SELECT `Name` FROM schools WHERE ID IN (SELECT ID FROM scores WHERE Year = 2014)"
    items = sql_items(sql, schema_of(school_db))
    assert items.columns == {"schools.name", "schools.id", "scores.id", "scores.year"}


def test_sql_items_ignores_double_quoted_string_literals(school_db: Path) -> None:
    items = sql_items('SELECT Name FROM schools WHERE County = "Alameda"', schema_of(school_db))
    assert items.columns == {"schools.name", "schools.county"}


# ---------------------------------------------------------------- column docs


def test_column_docs_read_mixed_encodings_and_case(school_db: Path) -> None:
    docs = {
        d.key: d for d in build_column_docs(school_db, school_db.parent / "database_description")
    }
    assert docs["schools.name"].description == "The school name \u2013 official"  # cp1252 file
    assert docs["schools.id"].expanded_name == "school id"  # "id" matched "ID"
    assert docs["scores.avgmath"].expanded_name == "average math score"  # BOM stripped
    assert docs["schools.id"].is_pk
    assert docs["staff.schoolid"].fk_to == ["schools.ID"]
    assert "Directly funded" in docs["schools.fundingtype"].sample_values


# ---------------------------------------------------------------- linker


def make_linker(tmp_path: Path, **kw) -> SchemaLinker:
    return SchemaLinker(HashingEmbedder(), cache_dir=tmp_path / "cache", **kw)


def test_candidate_phrases() -> None:
    phrases = candidate_phrases(
        "How many 'Directly Funded' schools opened in the county of Stanislaus?"
    )
    assert {"directly funded", "stanislaus", "county of stanislaus"} <= phrases
    assert "the" not in phrases and "how many" not in phrases


def test_value_match_finds_column_with_stored_casing(school_db: Path, tmp_path: Path) -> None:
    linker = make_linker(tmp_path, top_k=1)
    link = linker.link(
        "How many schools are Directly Funded?",
        "",
        school_db,
        school_db.parent / "database_description",
    )
    assert "value" in link.columns["schools.fundingtype"]
    assert link.matched_values["schools.fundingtype"] == ["Directly funded"]


def test_single_word_value_match_is_case_sensitive(school_db: Path, tmp_path: Path) -> None:
    linker = make_linker(tmp_path, top_k=1, use_names=False)
    ddir = school_db.parent / "database_description"
    assert "schools.name" not in linker.link("an oak tree", "", school_db, ddir).matched_values
    assert linker.link("school Oak", "", school_db, ddir).matched_values["schools.name"] == ["Oak"]


def test_name_mention_and_structural_keys(school_db: Path, tmp_path: Path) -> None:
    linker = make_linker(tmp_path, top_k=1, use_values=False)
    # "County" (schools) and "AvgMath" (scores) are named, so both tables are kept by `name`.
    link = linker.link(
        "Average math score of schools in each County?",
        "average math score refers to AvgMath",
        school_db,
        school_db.parent / "database_description",
    )
    assert "name" in link.columns["scores.avgmath"] and "name" in link.columns["schools.county"]
    # No FK is declared between schools and scores: the shared id column is kept as a join key.
    assert "key" in link.columns["schools.id"] and "key" in link.columns["scores.id"]
    assert "staff" not in link.tables


def test_declared_fk_kept_when_both_tables_kept(school_db: Path, tmp_path: Path) -> None:
    linker = make_linker(tmp_path, top_k=1, use_values=False)
    link = linker.link(
        "Salary of staff at the school in County Alameda",
        "salary refers to Salary",
        school_db,
        school_db.parent / "database_description",
    )
    assert {"schools", "staff"} <= link.tables
    assert "key" in link.columns["staff.schoolid"]
    assert "key" in link.columns["schools.id"]


def test_linker_top_k_bounds_embedding_picks(school_db: Path, tmp_path: Path) -> None:
    linker = make_linker(tmp_path, top_k=2, use_values=False, use_names=False)
    link = linker.link("xyz", "", school_db, school_db.parent / "database_description")
    assert sum("embed" in r for r in link.columns.values()) == 2


# ---------------------------------------------------------------- rendering + agent


def test_render_annotated_prunes_and_keeps_fk(school_db: Path) -> None:
    docs = build_column_docs(school_db, school_db.parent / "database_description")
    text = render_annotated(
        docs,
        keep={"schools.id", "schools.name", "staff.schoolid", "staff.salary"},
        matched_values={"schools.name": ["Oak"]},
    )
    assert "CREATE TABLE scores" not in text
    assert "County" not in text
    assert "FOREIGN KEY (SchoolID) REFERENCES schools(ID)" in text
    assert "question mentions stored value(s): 'Oak'" in text
    assert "ID INTEGER PRIMARY KEY" in text


def test_render_annotated_without_docs_is_plain(school_db: Path) -> None:
    docs = build_column_docs(school_db, school_db.parent / "database_description")
    text = render_annotated(docs, descriptions=False, sample_values=False)
    assert "--" not in text and text.count("CREATE TABLE") == 3


def test_agent_with_linking_prompts_pruned_schema(school_db: Path, tmp_path: Path) -> None:
    cfg = AgentConfig(schema_format="annotated")
    linker = make_linker(tmp_path, top_k=1)
    llm = FakeLLM("```sql\nSELECT count(*) FROM schools\n```")
    agent = Agent(llm, cfg, linker=linker, cache_dir=tmp_path / "cache")
    result = agent.answer("How many schools are Directly Funded?", "", school_db)
    prompt = llm.calls[0][-1]["content"]
    assert "FundingType" in prompt and "'Directly funded'" in prompt
    assert "Salary" not in prompt  # staff table not linked
    assert result.link is not None and result.to_dict()["linked_columns"]


def test_linking_requires_annotated_format(school_db: Path, tmp_path: Path) -> None:
    agent = Agent(FakeLLM("SELECT 1"), AgentConfig(), linker=make_linker(tmp_path))
    with pytest.raises(ValueError, match="annotated"):
        agent.answer("q", "", school_db)
