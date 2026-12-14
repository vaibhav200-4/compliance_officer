# test_report_agent_unit.py

from app.reports.report_agent import ReportAgent

def test_report_agent_in_memory(tmp_path):
    agent = ReportAgent(output_dir=tmp_path)

    # 1. Consume group 14.1
    group_14_1 = {
        "article_number": 14,
        "group_id": "14.1",
        "principle": "Controller identification",
        "status": "MET",
        "sub_obligations": []
    }
    agent.consume_result(group_14_1)

    # 2. Consume group 14.2
    group_14_2 = {
        "article_number": 14,
        "group_id": "14.2",
        "principle": "Purpose of processing",
        "status": "NOT_MET",
        "sub_obligations": []
    }
    agent.consume_result(group_14_2)

    # 3. Consume group 14.1 again (duplicate)
    agent.consume_result(group_14_1)

    # 4. Consume article 14 summary
    article_14_summary = {
        "article_number": 14,
        "article_title": "Information to be provided where personal data have not been obtained from data subject",
        "status": "PARTIALLY_MET",
        "confidence": 0.75,
        "groups": [group_14_1, group_14_2]
    }
    agent.consume_result(article_14_summary)

    # Verify progress
    progress = agent.get_progress()
    print("Progress:", progress)
    assert progress["articles_received"] == 1
    assert progress["groups_received"] == 2

    # Finalize report in memory
    report = agent.finalize_report(company_name="Test Co", policy_name="Test Policy")
    
    assert report["company_name"] == "Test Co"
    assert len(report["all_groups"]) == 2
    
    group_ids = [g["group_id"] for g in report["all_groups"]]
    assert sorted(group_ids) == ["14.1", "14.2"]

    print("UNIT TEST PASSED CLEANLY!")



def test_provisional_score_excludes_unresolved_obligations(tmp_path):
    from app.reports.report_agent import ReportAgent

    results = [
        {"article_number": 2, "status": "INSUFFICIENT_EVIDENCE", "groups": []},
        {"article_number": 6, "status": "FAILED", "groups": [
            {"group_id": "6.1", "status": "FAILED", "obligation_count": 4, "sub_obligations": [
                {"status": "MET"}, {"status": "INSUFFICIENT_EVIDENCE"},
                {"status": "NOT_APPLICABLE"},
            ]},
        ]},
        {"article_number": 7, "status": "NOT_MET", "groups": [
            {"group_id": "7.1", "status": "NOT_MET", "obligation_count": 1,
             "sub_obligations": [{"status": "NOT_MET"}]},
        ]},
    ]
    report = ReportAgent(tmp_path).generate_report(results)
    assert report["overall_score"] == 50.0
    assert report["score_eligible_obligations"] == 2
    assert report["assessment_coverage"] == 80.0
    assert report["score_provisional"]
    assert report["failed_groups"] == 1 and report["validated_groups"] == 1
    assert report["article_results"]["2"]["assessment_role"] == "APPLICABILITY"
    assert "Provisional Compliance Score" in (tmp_path / "report.md").read_text(encoding="utf-8")
