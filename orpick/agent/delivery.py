"""Small deterministic reports from fixed verification facts, no model calls."""


def delivery_brief(kind,recipe_id,delivery):
    primal=bool(delivery.get('primal_valid'))
    met=bool(delivery.get('requirement_met'))
    gap=(delivery.get('gap_check') or {}).get('relative_gap',delivery.get('relative_gap_diagnostic'))
    text=[str(kind)+'：'+('原题验解通过' if primal else '未取得通过原题验解的解')]
    if primal and delivery.get('objective') is not None:text.append('目标值 '+format(delivery['objective'],'.10g'))
    if gap is not None:text.append('相对 gap '+format(100*gap,'.6g')+'%')
    if kind=='C' and delivery.get('target_relative_gap') is not None:
        text.append('目标 gap '+format(100*delivery['target_relative_gap'],'.6g')+'%')
    stage=delivery.get('failure_stage')
    text.append('流程未完成，阶段：'+stage if stage else '数值交付条件'+('达标' if met else '未达标'))
    if kind=='F' and primal:text.append('仅保证原题可行，未承诺解质量')
    reasons=list(delivery.get('failure_reasons') or [])
    if not met and reasons:text.append('原因：'+', '.join(reasons))
    text.append('是否按时达标见最终交付状态')
    return {'task':kind,'recipe_id':recipe_id,'primal_valid':primal,
        'numerical_requirements_met':met,'objective':delivery.get('objective'),
        'relative_gap':gap,'failure_reasons':reasons,'text':'；'.join(text)+'。',
        'failure_stage':stage,
        'assignment_artifact':'SOLUTION.json.gz' if primal else None,
        'task_verdict_source':'SERVICE_RESULT.json:task_success','source':'programmatic_verified_facts'}
