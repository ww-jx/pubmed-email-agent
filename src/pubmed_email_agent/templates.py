MEDICAL_DISCLAIMER = (
    "This email is for general information only and is not medical advice, "
    "diagnosis or treatment. The summaries are written by AI and may contain "
    "mistakes, so check the original articles. Always speak to your doctor or "
    "another qualified health professional before making any decision about your "
    "health, and never delay seeking advice because of something in this email."
)

# html block, so markdown conversion leaves signed links unchanged
EMAIL_FOOTER = """

<div>
<h2>How relevant were these articles?</h2>
<p><small>1 = Not Relevant, 5 = Very Relevant</small></p>
{article_ratings}
<p>The GiraffeGuru Team</p>
<hr>
<p><small><em>{disclaimer}</em></small></p>
<p><small><a href="{unsubscribe_url}">Unsubscribe</a></small></p>
</div>
"""
