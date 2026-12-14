"""Streamlit operator interface backed by the public FastAPI contract."""

from __future__ import annotations

import json
import os
from urllib.error import HTTPError
from urllib.parse import quote
from urllib.request import Request, urlopen

import streamlit as st


def _request(base_url: str, method: str, path: str, payload: object | None = None) -> object:
    data = None if payload is None else json.dumps(payload).encode()
    request = Request(
        base_url.rstrip("/") + path,
        method=method,
        data=data,
        headers={"Content-Type": "application/json"},
    )
    try:
        with urlopen(request, timeout=30) as response:
            return json.loads(response.read())
    except HTTPError as error:
        detail = error.read().decode(errors="replace")
        raise RuntimeError(f"API returned {error.code}: {detail}") from error


def main() -> None:
    st.set_page_config(page_title="ExperimentForge", layout="wide")
    st.title("ExperimentForge")
    default_api_url = os.getenv("EXPERIMENTFORGE_API_URL", "http://127.0.0.1:8000")
    base_url = st.sidebar.text_input("API URL", default_api_url)
    page = st.sidebar.radio(
        "View", ["Start campaign", "Campaign status", "Compare runs", "Artifacts"]
    )
    if page == "Start campaign":
        task_id = st.number_input("OpenML task ID", min_value=1, value=361235)
        objective = st.text_area(
            "Objective", "Improve validated performance with bounded reproducible experiments."
        )
        exceptional = st.checkbox("Request exceptional action")
        if st.button("Start"):
            try:
                result = _request(
                    base_url,
                    "POST",
                    "/campaigns",
                    {
                        "task_id": task_id,
                        "objective": objective,
                        "exceptional_action": exceptional,
                    },
                )
                st.success("Campaign checkpointed")
                st.json(result)
            except RuntimeError as error:
                st.error(str(error))
    elif page == "Campaign status":
        campaign_id = st.text_input("Campaign UUID")
        if st.button("Refresh") and campaign_id:
            try:
                state = _request(base_url, "GET", f"/campaigns/{campaign_id}")
                st.json(state)
            except RuntimeError as error:
                st.error(str(error))
        approved_by = st.text_input("Approver identity")
        controls = st.columns(2)
        if controls[0].button("Resume") and campaign_id:
            try:
                state = _request(
                    base_url,
                    "POST",
                    f"/campaigns/{campaign_id}/resume",
                    {"approve": bool(approved_by), "approved_by": approved_by or None},
                )
                st.json(state)
            except RuntimeError as error:
                st.error(str(error))
        if controls[1].button("Cancel") and campaign_id:
            try:
                st.json(_request(base_url, "POST", f"/campaigns/{campaign_id}/cancel", {}))
            except RuntimeError as error:
                st.error(str(error))
    elif page == "Compare runs":
        baseline = st.file_uploader("Baseline result JSON", type="json")
        challenger = st.file_uploader("Challenger result JSON", type="json")
        threshold = st.number_input("Practical threshold", min_value=0.0, value=0.0)
        if st.button("Compare") and baseline and challenger:
            try:
                result = _request(
                    base_url,
                    "POST",
                    "/comparisons",
                    {
                        "baseline": json.load(baseline),
                        "challenger": json.load(challenger),
                        "practical_threshold": threshold,
                    },
                )
                st.json(result)
            except (RuntimeError, ValueError) as error:
                st.error(str(error))
    else:
        prefix = st.text_input("Artifact prefix")
        if st.button("Browse"):
            try:
                encoded_prefix = quote(prefix, safe="/")
                artifacts = _request(base_url, "GET", f"/artifacts?prefix={encoded_prefix}")
                st.dataframe(artifacts, use_container_width=True)
                if isinstance(artifacts, list):
                    for artifact in artifacts:
                        if isinstance(artifact, dict) and "path" in artifact:
                            path = quote(str(artifact["path"]), safe="/")
                            st.markdown(
                                f"[Download `{artifact['path']}`]({base_url}/artifacts/{path})"
                            )
            except RuntimeError as error:
                st.error(str(error))


if __name__ == "__main__":
    main()
